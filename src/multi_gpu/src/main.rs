use lender::prelude::*;
use mpi::collective::SystemOperation;
use mpi::traits::*;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;
use webgraph::prelude::*;

#[repr(C)]
struct Chunk {
    edges: *const u64,
    size: usize,
}

#[repr(C)]
struct Batch {
    chunks: *const Chunk,
    len: usize,
    size: u32,
}

extern "C" {
    fn cudaGetDeviceCount(count: *mut i32) -> i32;
    fn init_worker(gpu_id: i32);
    fn count_column(batches: *const Batch, len: usize, vertices: u32) -> u64;
}

struct Column {
    col: usize,
    batches: Vec<Range<usize>>,
    weight: usize,
}

// A block row stores edges by the partition of the smaller endpoint.
// Derive prefix lengths once, outside the per-edge loading loop.
fn prefix_lengths(graph: &[Vec<Vec<u64>>]) -> Vec<Vec<usize>> {
    graph
        .iter()
        .map(|row| {
            let mut sum = 0;
            row.iter()
                .map(|block| {
                    sum += block.len();
                    sum
                })
                .collect()
        })
        .collect()
}

// Keep both edges ending at k on the same GPU. Split only between
// partition rows, never inside a row, even when it exceeds the soft target.
fn schedule(
    prefix: &[Vec<usize>],
    owned: Range<usize>,
    target: usize,
) -> anyhow::Result<Vec<Column>> {
    let mut jobs = Vec::new();
    for col in owned {
        let cols = prefix[col][col];
        if cols == 0 {
            continue;
        }
        let mut batches = vec![col..col + 1];
        let mut start = col + 1;
        let mut size = 0;
        let mut weight = cols;
        for (row, counts) in prefix.iter().enumerate().skip(start) {
            let edges = counts[col];
            if size > 0 && size + edges > target {
                batches.push(start..row);
                start = row;
                size = 0;
            }
            size += edges;
            weight += edges;
        }
        if size > 0 {
            batches.push(start..prefix.len());
        }
        for rows in &batches {
            let total: usize = rows.clone().map(|r| prefix[r][col]).sum();
            anyhow::ensure!(total <= i32::MAX as usize,
                "Column {col}, rows {rows:?} exceed the CUDA item limit. Increase the partition count.");
        }
        jobs.push(Column {
            col,
            batches,
            weight,
        });
    }
    // Start the largest transfers first to reduce the tail on busy GPUs.
    jobs.sort_unstable_by_key(|job| std::cmp::Reverse(job.weight));
    Ok(jobs)
}

impl Column {
    fn count(&self, graph: &[Vec<Vec<u64>>], vertices: u32) -> u64 {
        // Keep both levels of borrowed storage alive until CUDA returns.
        let chunks: Vec<Vec<Chunk>> = self
            .batches
            .iter()
            .map(|rows| {
                graph[rows.clone()]
                    .iter()
                    .flat_map(|row| &row[..=self.col])
                    .filter(|edges| !edges.is_empty())
                    .map(|edges| Chunk {
                        edges: edges.as_ptr(),
                        size: edges.len(),
                    })
                    .collect()
            })
            .collect();
        let batches: Vec<Batch> = chunks
            .iter()
            .map(|parts| Batch {
                chunks: parts.as_ptr(),
                len: parts.len(),
                size: parts.iter().map(|part| part.size).sum::<usize>() as u32,
            })
            .collect();
        // SAFETY: schedule bounds each nonempty batch by INT_MAX. Neither
        // graph nor the chunk vectors move while this worker holds them.
        unsafe { count_column(batches.as_ptr(), batches.len(), vertices) }
    }
}

fn read_properties(basename: &str) -> HashMap<String, String> {
    let path = format!("{}.properties", basename);
    let contents = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("Failed to read properties file {}: {}", path, e));

    contents
        .lines()
        .filter_map(|line| {
            let mut parts = line.splitn(2, '=');
            let key = parts.next()?.trim().to_string();
            let value = parts.next()?.trim().to_string();
            Some((key, value))
        })
        .collect()
}

fn get_available_memory_gib() -> f64 {
    let meminfo = fs::read_to_string("/proc/meminfo").expect("Failed to read /proc/meminfo");
    for line in meminfo.lines() {
        if line.starts_with("MemAvailable:") {
            let kb: u64 = line
                .split_whitespace()
                .nth(1)
                .expect("Failed to parse MemAvailable")
                .parse()
                .expect("Failed to convert to u64");
            return kb as f64 / (1024.0 * 1024.0);
        }
    }
    panic!("MemAvailable not found in /proc/meminfo");
}

fn main() -> anyhow::Result<()> {
    // MPI managing
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let rank = world.rank(); // Which node am I?
    let size = world.size(); // How many nodes are available?

    let mut num_devices: i32 = 0;
    let status = unsafe { cudaGetDeviceCount(&mut num_devices) };
    if status != 0 || num_devices <= 0 {
        eprintln!("Rank {rank}: no CUDA devices (status {status})");
        world.abort(1);
    }
    println!("Number of GPUs on node {}: {}", rank, num_devices);

    // Read arguments (graph and number of partitions)
    let basename = env::args()
        .nth(1)
        .expect("Please provide graph basename as argument");
    let graph = BvGraphSeq::with_basename(basename.clone()).load()?;
    let mut iter = graph.iter();
    // Number of partitions needed to cover the whole graph
    let num_partitions: usize = env::args()
        .nth(2)
        .expect("Please provide a partition size")
        .parse()
        .expect("Partition size must be a valid usize");
    // Important variables
    let num_nodes = graph.num_nodes();
    anyhow::ensure!(
        num_nodes > 0 && num_nodes <= (u32::MAX & !31) as usize,
        "Graph dimension exceeds the padded 32-bit vertex range or is zero"
    );
    anyhow::ensure!(num_partitions > 0, "Partition count must be positive");
    let block_size = num_nodes.div_ceil(num_partitions).div_ceil(32) * 32;
    let num_partitions = num_nodes.div_ceil(block_size);
    let start = num_partitions * rank as usize / size as usize;
    let end = num_partitions * (rank as usize + 1) / size as usize;

    let mut cols_rows_zipped_vec: Vec<Vec<Vec<u64>>> = (1..=num_partitions)
        .map(|width| vec![Vec::new(); width])
        .collect();
    let total = num_nodes as u64;
    let step_ratio = 10;

    // Iterate over the graph and distribute coordinates into cols_rows_zipped_vec
    let mut counter = 0;
    let print_progress = |progress: u64, edges_loaded: usize, load_start: &Instant| {
        let mem_gib = (edges_loaded * 8) as f64 / (1u64 << 30) as f64;
        let host_free_gib = get_available_memory_gib();
        let elapsed = load_start.elapsed().as_secs_f64();
        let rate = if elapsed > 0.0 {
            edges_loaded as f64 / elapsed
        } else {
            0.0
        };
        println!(
            "Loading {:3}% | graph mem: {:6.2} GiB | host free: {:7.2} GiB | rate: {:>9.0} edges/s",
            progress, mem_gib, host_free_gib, rate
        );
        io::stdout().flush().unwrap();
    };

    // Load data
    let load_start = Instant::now();
    while let Some((src, successors)) = iter.next() {
        // Custom progress bar
        if rank == 0 && (counter % (total / step_ratio).max(1) == 0 || counter == total - 1) {
            let progress = (counter * 100 + total / 2) / total;
            let edges_loaded: usize = cols_rows_zipped_vec
                .iter()
                .flat_map(|row| row.iter())
                .map(|block| block.len())
                .sum();
            print_progress(progress, edges_loaded, &load_start);
            io::stdout().flush().unwrap();
        }

        for dst in successors {
            // Flip variables if src < dst. Skip cases where src == dst
            let (row, col) = if dst < src {
                (src, dst)
            } else if src < dst {
                (dst, src)
            } else {
                continue;
            };
            // Keep the blocks needed by this rank’s middle partitions.
            if start < end && col / block_size < end && start <= row / block_size {
                let packed = ((col as u64) << 32) | (row as u64);
                cols_rows_zipped_vec[row / block_size][col / block_size].push(packed);
            }
        }
        counter += 1;
    }
    // Synchronize all ranks
    world.barrier();
    let load_duration = load_start.elapsed().as_secs_f64();

    if rank == 0 {
        println!("Counting triangles...")
    };
    let target: usize = match env::var("TRIBIT_BATCH_EDGES") {
        Ok(value) => value.parse()?,
        Err(_) => 1_000_000_000,
    };
    anyhow::ensure!(
        (1..=i32::MAX as usize).contains(&target),
        "Invalid TRIBIT_BATCH_EDGES"
    );
    let jobs = match schedule(&prefix_lengths(&cols_rows_zipped_vec), start..end, target) {
        Ok(jobs) => jobs,
        Err(error) => {
            eprintln!("Rank {rank}: {error}");
            world.abort(1);
        }
    };
    let local_tasks: u64 = jobs.iter().map(|job| job.batches.len() as u64).sum();
    let next = AtomicUsize::new(0);
    world.barrier();
    let start_processing = Instant::now();
    let local_tc: u64 = thread::scope(|scope| {
        let worker = |gpu_id| {
            unsafe { init_worker(gpu_id) };
            let mut count = 0u64;
            while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                count += job.count(&cols_rows_zipped_vec, num_nodes as u32);
            }
            count
        };
        let handles: Vec<_> = (0..num_devices)
            .map(|gpu_id| scope.spawn(move || worker(gpu_id)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });

    let mut global_tc: u64 = 0;
    world.all_reduce_into(&local_tc, &mut global_tc, SystemOperation::sum());
    let counting_time = start_processing.elapsed().as_secs_f64();

    // Sum up total number of devices
    let local_devices = num_devices as u64;
    let mut total_devices: u64 = 0;
    world.all_reduce_into(&local_devices, &mut total_devices, SystemOperation::sum());

    // Sum up total number of tasks
    let mut global_tasks: u64 = 0;
    world.all_reduce_into(&local_tasks, &mut global_tasks, SystemOperation::sum());

    if rank == 0 {
        let triangles_per_sec = if counting_time > 0.0 {
            global_tc as f64 / counting_time
        } else {
            0.0
        };

        let props = read_properties(&basename);
        let declared_nodes: u64 = props.get("nodes").and_then(|s| s.parse().ok()).unwrap_or(0);
        let declared_arcs: u64 = props.get("arcs").and_then(|s| s.parse().ok()).unwrap_or(0);
        let graph_mem_gib = (declared_arcs * 8) as f64 / (1u64 << 30) as f64;

        println!(
            "============================================================\n\
             {:^60}\n\
             ============================================================\n\
             Graph               : {}\n\
             Nodes (declared)    : {}\n\
             Arcs (declared)     : {}\n\
             Graph memory (GiB)  : {:.2}\n\
             Load time (s)       : {:.2}\n\
             Partition           : {}\n\
             Tasks processed     : {}\n\
             Triangles           : {}\n\
             Counting time (s)   : {:.6}\n\
             GPUs                : {}\n\
             Triangles/sec       : {:.2e}\n\
             ============================================================",
            "Triangle Counting Summary",
            basename,
            declared_nodes,
            declared_arcs,
            graph_mem_gib,
            load_duration,
            num_partitions,
            global_tasks,
            global_tc,
            counting_time,
            total_devices,
            triangles_per_sec
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_respects_ownership_and_keeps_rows_whole() {
        let prefix = vec![
            vec![0],
            vec![3, 5],
            vec![2, 4, 6],
            vec![0, 0, 1, 3],
            vec![2, 8, 8, 9, 10],
        ];
        let jobs = schedule(&prefix, 0..2, 5).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].col, 1);
        assert_eq!(jobs[0].batches, [1..2, 2..4, 4..5]);
        assert_eq!(jobs[0].weight, 17);
        assert!(schedule(&prefix, 2..2, 5).unwrap().is_empty());
        assert!(schedule(&[vec![i32::MAX as usize + 1]], 0..1, 1).is_err());
    }

    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn tiled_counts_match_cpu_across_batches() {
        unsafe { init_worker(0) };
        // Include holes, reciprocal arcs, and closures across 16/32-bit boundaries.
        let n: usize = 305;
        let mut edges = Vec::new();
        let mut adjacency = vec![vec![false; n]; n];
        for i in 0..n {
            for k in i + 1..n {
                if (i * 73 + k * 31 + i * k) % 17 < 6 {
                    adjacency[i][k] = true;
                    edges.push((i, k));
                    if k % 3 == 0 {
                        edges.push((i, k));
                    }
                }
            }
        }
        let mut expected = 0;
        for i in 0..n {
            for v in i + 1..n {
                if adjacency[i][v] {
                    expected += (v + 1..n)
                        .filter(|&k| adjacency[i][k] && adjacency[v][k])
                        .count() as u64;
                }
            }
        }
        for width in [32, 128, 320] {
            let parts = n.div_ceil(width);
            let mut graph: Vec<Vec<Vec<u64>>> = (1..=parts).map(|p| vec![vec![]; p]).collect();
            for &(i, k) in &edges {
                graph[k / width][i / width].push(((i as u64) << 32) | k as u64);
            }
            for target in [1, 1000, 100000] {
                let jobs = schedule(&prefix_lengths(&graph), 0..parts, target).unwrap();
                let actual: u64 = jobs.iter().map(|job| job.count(&graph, n as u32)).sum();
                assert_eq!(
                    actual, expected,
                    "partition width {width}, batch target {target}"
                );
            }
        }
    }
}
