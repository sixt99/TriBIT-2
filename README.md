# TriBIT

This repository contains instructions to deploy and run TriBIT, an efficient triangle-counting algorithm that leverages binary TCUs, on both single-GPU and multi-GPU setups. For SC26 reproducibility, please see `artifact/README.md`.

### Experimental single-GPU LLᵀ with 128-bit row bitmaps

The `single-gpu-llt-128` branch stores one row ID and four 32-bit words
for every nonempty (128-vertex slice, row) pair in L. Empty rows within
a slice consume no bitmap payload. The directory returns a one-based
row position, reserving zero for a miss.

Each lane quartet supplies all four words of a row to the binary
`m16n8k128` instruction. For ordered vertices i < v < k, the warp
intersects rows v and k over the slice containing i. Because all v
in the tile belong to one aligned group of 16 IDs, a single word of
the closing-edge bitmap suffices to test L[k,v]. The branch keeps
adaptive ordering and leaf pruning. Multi-GPU execution continues
to use the original layouts.

## 1. Prerequisites

- For single-GPU experiments, an H100 GPU or similar.
- For multi-GPU and scalability experiments, access to a multi-GPU / multi-node SLURM cluster.
- The experiments below can be run natively (no container required) or by using a Singularity/Apptainer image (`tribit.sif`), which already contains the built executables and Python dependencies (recommended).
- You can install Singularity/Apptainer by running
```bash
sudo apt update
sudo apt install singularity-container
```

## 2. Building a Singularity Image (recommended)

**Option 1: Pull `.sif`**
```bash
singularity pull tribit.sif library://sixte99/tribit/tribit:v3
```

**Option 2: Build with Docker, then convert to `.sif`**

```bash
docker build -t tribit .
docker save tribit -o tribit.tar
singularity build tribit.sif docker-archive://tribit.tar
```

**Option 3: Build directly with Singularity/Apptainer**

```bash
sudo singularity build tribit.sif tribit.def
```

## 3. Building TriBIT From Scratch

If no container is used, TriBIT can be built natively. This requires:

- **CUDA 12.8** (`nvcc`) with an H100-compatible architecture (`compute_90`/`sm_90`).
- **CCCL v3.3.0**, installed under the CUDA targets directory.
- **Rust** (via `rustup`, toolchain `1.92.0`) for the multi-GPU components.
- An **MPI implementation** (e.g. OpenMPI with libopenmpi-dev, openmpi-bin, and PMIx via libpmix-dev, libpmix2; or Intel MPI v2021.16, bundled with Intel oneAPI 2025.2) for multi-node/multi-GPU communication.
- Standard build tools: `build-essential`, `cmake`, `git`, `pkg-config`, `libssl-dev`, `libclang-dev`.

Once dependencies are installed, build both the single-GPU and multi-GPU executables with:

```bash
make            # builds both single-GPU (tribit) and multi-GPU (Rust + CUDA) targets
make single     # builds only the single-GPU executable
make multi      # builds only the multi-GPU executable
make clean      # removes all build artifacts
```

This produces:
- `tribit`: the single-GPU binary.
- `src/multi_gpu/target/release/rs`: the multi-GPU executable.

## 4. Run Single-GPU TriBIT

This branch builds a single-GPU executable with one counting algorithm, masked `L × Lᵀ`. Build from source with `make single` to use it. The published image and the multi-GPU executable have separate implementations.

[The single-GPU driver](src/single_gpu/tribit.cu) samples the input to choose a layout and ordering. Depending on locality and degree skew, it can rank vertices, slices or strips by degree. On eligible leaf-heavy inputs it removes edges incident to vertices seen only once and compacts the surviving IDs. Every triangle needs two incident edges at each vertex.

| Layout of L | Source bits per intersection | Lookup |
|---|---:|---|
| [Indexed tiles](src/common/tiles.cuh) | 32, padded to 128 | Compressed columns with a row index |
| [Sparse strips](src/single_gpu/tribit.cu) | 128 | Bitmap rank or bounded hash table |
| [Dense strips](src/common/strips.cuh) | 128 or 256 | Packed triangular array |

All layouts compute the same sum. For each pair `v < k`, binary Tensor Core MMA counts common earlier neighbors `i` in rows `v` and `k` of L. Only entries with closing edge `L[k,v]` contribute. This assigns each triangle `i < v < k` to one pair and one source slice or strip. OR combines duplicate and reversed edges.

If sparse strips exceed their storage budget, counting falls back to indexed LLᵀ tiles. No path builds U or uses scalar intersections to count triangles. Ordinary GPU instructions still handle indexing, closing-edge masks and the 64-bit reduction.

```bash
./tribit -i wiki-Vote.mtx
```

If using the `.sif` file:

```bash
singularity exec --nv tribit.sif /app/./tribit -i wiki-Vote.mtx
```

The single-GPU executable reads a seekable Matrix Market file using up to 16 CPU workers, limited by CPU affinity and file size. The reported preprocessing and kernel times exclude file loading, host-to-device transfers and warmup. Use `time ./tribit -i wiki-Vote.mtx` to measure the full run.

The single-GPU code extends [TriBIT Algorithms 1–3](https://arxiv.org/html/2612.11591v1) with adaptive vertex ordering. It samples up to 65,536 input entries on the GPU. For skewed graphs it ranks vertices or whole 32-vertex groups by approximate degree. Other graphs retain the input order. The permutation preserves the undirected triangle count. Duplicate entries may influence the order but are removed before counting.

### Packed lower-triangle strips

When nearby edges share enough bitmap entries, TriBIT can use just the lower triangle `L`. Each binary Tensor Core instruction intersects 16 middle vertices with eight destinations across four or eight 32-vertex slices (`m16n8k128` or `m16n8k256`). For each result, the warp checks the closing edge in `L`. Only triples ordered as `i < v < k` contribute.

For sufficiently dense inputs of up to 262,144 vertices, TriBIT can store the entire triangular array of strips. Each warp processes a 32 × 8 output tile with two MMA instructions. Both 16-row halves reuse the same B fragment and the same 32-bit closing-edge word for each destination. A single bitmap indexes both halves.

For clustered sparse inputs, TriBIT ranks whole 128-vertex strips by sampled degree. Each occupied 128 × 16 tile stores 64 masks and a set of active subtiles. A warp scans the shorter list of tiles and probes the other strip.

* When the directory needs at most one pair of words per three input entries, a bitmap marks every occupied tile. A prefix sum of word populations plus a population count within the target word gives the exact tile position. Only occupied tiles need storage.
* For larger directories, a bitmap filters probes into a bounded hash table. One lane per group of matching edges probes the keys. It only attempts to claim an empty slot. The filter grows when the table is at least half full.

If the bitmap finds too many tiles or a hash insertion exceeds its probe limit, TriBIT discards the attempt and uses compressed masks. Preprocessing includes any unsuccessful packing attempt.

### Compressed masks

Preprocessing includes sampling, relabeling, sorting, and index construction. For large inputs that retain their vertex IDs, TriBIT checks whether the resident edges are strictly increasing by source and destination. If IDs fit in 27 bits and every group of 32 sources contains at most 1,024 edges, one CUDA block per group sorts the lower keys in registers and shared memory. The original edges already supply sorted upper rows. An inversion, duplicate, or oversized group selects the general path.

The general path groups lower entries by source group and destination. Bitwise OR combines repeated lanes, so the first radix sort can skip the five lane bits when duplicate removal is deferred. A stable source sort then brings identical edges together for removal. When memory is tight or slice ordering produces dense groups, TriBIT removes duplicates before building the lower masks. For at least one million entries it checks for adjacent duplicates before copying the data for compaction. Each nonempty column writes its end offset once, and a prefix maximum fills gaps left by empty columns.

When the padded vertex count fits within the non-loop entry count and GPU memory permits, TriBIT uploads the input once for both runs and builds a lookup index. The retained input costs eight bytes per non-loop entry and the index costs eight bytes per compressed lower mask. Dense degree-ranked columns store masks directly when the whole remaining row range fits in that space. Otherwise each index entry stores an end offset and a 32-bit bitmap. Near the diagonal, or near the highest IDs for degree-ranked vertices, a population count locates the mask directly. In sparse buckets the bitmap filters misses and TriBIT checks the row ID before using a mask. When the input cannot stay resident, TriBIT uploads each run separately and packs in place. The ordinary low-memory traversal searches sorted rows directly. The batched path described below builds an index.

### Degree-ranked graphs and Kron

For very sparse graphs with extreme endpoint skew, TriBIT first removes edges incident to a vertex with fewer than two input records. Such a vertex cannot participate in a triangle. Parallel edges can prevent removal, but the normal deduplication still handles them. If fewer than one edge remains per four vertex IDs, TriBIT sorts only the vertices still referenced by an edge.

For large degree-ranked graphs, TriBIT selects tasks directly from sorted runs in the upper triangle `U`. The first entry of each run forms its 32-bit mask. It skips work with no possible next neighbor. Sorting these tasks by column helps nearby warps reuse lower masks. Four lanes per task independently intersect the remaining short lists using population counts. Smaller inputs keep the original mask traversal with binary Tensor Core instructions.

A GPU sample of 131,072 upper edges estimates how much work is concentrated near the highest-degree vertices. When the estimate justifies it, TriBIT also packs a dense suffix of `U` into three bands of decreasing width. A warp combines eight `m16n8k256` binary Tensor Core instructions per inner block to compute a 32 × 32 tile of `U Uᵀ`. The closing-edge mask is applied after accumulation. For `i < v < k`, the edge `(i,v)` determines which kernel counts the triangle. Both other edges lie inside the packed region whenever that edge does.

When a large input cannot stay resident and strip packing does not handle it, TriBIT can batch the degree-ranked tasks. It reuses the lower keys for the directory and the spare edge buffer for two arrays of 32-bit row indices. Each batch covers up to 2²⁷ upper entries, reduced to 2²⁵ when there are at least 256 unique edges per padded vertex. Each batch checks the previous global edge to avoid counting a run twice. Task selection and sorting are charged to preprocessing. Both counting kernels and the final reduction contribute to kernel time. The existing limit of 2³¹ − 1 non-loop input entries still applies.

After `make single`, run `python3 tests/single_gpu.py` on a GPU node to compare small graphs against a CPU reference and test analytically counted hub graphs. To compare the working tree with the pre-optimization commit, use a fresh output directory and run the following from the repository root.

```bash
python3 tests/compare_single_gpu.py af6bb8e artifact/results/check kron_g500-logn21 indochina-2004
```

Omit graph names to compare every primary matrix in `artifact/data`. See the [experiment report](docs/overnight-2026-12-25.md) for measurements and limitations.

## 5. Run Multi-GPU TriBIT

After `make multi`, run `src/multi_gpu/target/release/rs <WebGraph basename> <partitions>`.
Use one MPI rank per node with access to that node's GPUs. Each worker keeps a
middle partition on its GPU and processes later partition rows in batches.
For `i < v < k`, the partition of `v` owns the triangle. The diagonal batch
handles `k` in the same partition. Otherwise the batch containing `k`
provides both `(i,k)` and the closing edge `(v,k)`.

The two executables share the CUDA implementations in `src/common`. The
partitioned path preserves global vertex order and uses indexed lower masks
with `m16n8k128`, or packed `m16n8k256` strips when all batches in a column
meet the dense memory budget. The GPU retains the column's masks and tile
list while a separate stream transfers subsequent batches.

`TRIBIT_BATCH_EDGES` sets a soft target for each off-diagonal batch (default
1,000,000,000 input records). Lower it to reduce memory use. A partition row
stays intact even when larger than the target. Increase the partition count
if a single row is too large. Each batch must fit in GPU memory and contain
at most 2³¹ − 1 records. Use at least as many nonempty middle partitions as
GPU workers to expose enough parallelism.

Run the scheduler and GPU reference tests on a CUDA node after `make multi`.

```bash
cargo test --release --manifest-path src/multi_gpu/Cargo.toml -- --include-ignored
```

For comparison, commit `ee2de5c` contains the original two CUDA kernels.

An example is provided in `tribit_multi_gpu.sh`. Launch it with
```
sbatch --gres=gpu:<n_gpus_per_node> --nodes=<n_nodes> tribit_multi_gpu.sh
```
Feel free to modify `tribit_multi_gpu.sh` to fit your setup. Note: depending on the MPI implementation, the extra flag `--mpi=pmix` may have to be modified.
