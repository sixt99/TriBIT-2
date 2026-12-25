# TriBIT

This repository contains instructions to deploy and run TriBIT, an efficient triangle-counting algorithm that leverages binary TCUs, on both single-GPU and multi-GPU setups. For SC26 reproducibility, please see `artifact/README.md`.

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

For clustered sparse inputs, TriBIT ranks whole 128-vertex strips by sampled degree and inserts 128 × 16 tiles into a hash table sized in proportion to the input entry count. A warp scans the shorter list of occupied tiles and probes the other strip. A bitmap rules out missing tiles cheaply, and an exact key comparison verifies possible matches. When the table is at least half full, TriBIT allocates four times as many filter bits to reduce unsuccessful probes. If insertion exceeds the probe limit, TriBIT discards the table and processes the original edges with compressed masks. The reported preprocessing time includes any unsuccessful packing attempt.

### Compressed masks

Preprocessing includes sampling, relabeling, sorting, and index construction. For large inputs that retain their vertex IDs, TriBIT checks whether the resident edges are strictly increasing by source and destination. If IDs fit in 27 bits and every group of 32 sources contains at most 1,024 edges, one CUDA block per group sorts the lower keys in registers and shared memory. The original edges already supply sorted upper rows. An inversion, duplicate, or oversized group selects the general path.

The general path groups lower entries by source group and destination. Bitwise OR combines repeated lanes, so the first radix sort can skip the five lane bits when duplicate removal is deferred. A stable source sort then brings identical edges together for removal. When memory is tight or slice ordering produces dense groups, TriBIT removes duplicates before building the lower masks. For at least one million entries it checks for adjacent duplicates before copying the data for compaction. Each nonempty column writes its end offset once, and a prefix maximum fills gaps left by empty columns.

When the padded vertex count fits within the non-loop entry count and GPU memory permits, TriBIT uploads the input once for both runs and builds a lookup index. The retained input costs eight bytes per non-loop entry and the index costs eight bytes per compressed lower mask. Dense degree-ranked columns store masks directly when the whole remaining row range fits in that space. Otherwise each index entry stores an end offset and a 32-bit bitmap. Near the diagonal, or near the highest IDs for degree-ranked vertices, a population count locates the mask directly. In sparse buckets the bitmap filters misses and TriBIT checks the row ID before using a mask. With limited memory or many isolated vertices, TriBIT uploads each run separately, packs in place and searches sorted rows directly.

For large workloads with per-vertex ordering and an index, TriBIT sorts upper masks by column so neighboring warps can reuse the same lower-column data. This sort is included in preprocessing. With per-vertex ordering, each warp handles one upper mask by default. When the sorted work has at least four upper masks per five unique edges, each warp handles four masks. The other orderings always use four masks per warp. The binary Tensor Core instruction consumes register operands. The kernel time includes reducing the partial triangle counts. These changes affect block counts, memory use, and timing relative to the published implementation.

After `make single`, run `python3 tests/single_gpu.py` on a GPU node to compare small graphs against a CPU triangle counter and check input boundaries.

## 5. Run Multi-GPU TriBIT

An example is provided in `tribit_multi_gpu.sh`. Launch it with
```
sbatch --gres=gpu:<n_gpus_per_node> --nodes=<n_nodes> tribit_multi_gpu.sh
```
Feel free to modify `tribit_multi_gpu.sh` to fit your setup. Note: depending on the MPI implementation, the extra flag `--mpi=pmix` may have to be modified.
