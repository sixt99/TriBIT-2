#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/version.cuh>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/version.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cinttypes>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <limits>
#include <sched.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// Vertex IDs and the padded dimension must fit in one 32-bit word.
// Counts and offsets are bounded by the signed int input limit of CUB DeviceSelect.
using Vertex = uint32_t;
using Count = uint32_t;
using Mask = uint32_t;
using PackedEdge = uint64_t;  // Two vertex IDs, smaller ID in the high word.
using GlobalIndex = uint64_t;  // Flattened coordinates can exceed 32 bits.
using WarpCount = uint64_t;
using TriangleCount = unsigned long long;  // CUDA atomicAdd overload
static_assert(sizeof(TriangleCount) == 8);

constexpr Vertex max_dimension = UINT32_MAX - UINT32_MAX % 32;
constexpr Count max_edges = INT_MAX;

Vertex N;

template <typename T>
void device_alloc(T** devPtr, size_t size) {
  cudaMemPool_t pool;
  cudaDeviceGetDefaultMemPool(&pool, 0);
  cudaError_t status = cudaMallocFromPoolAsync(devPtr, size, pool, 0);
  if (status != cudaSuccess) {
    std::cerr << "cudaMalloc failed: " << cudaGetErrorString(status) << std::endl;
    exit(1);
  }
}

void device_free(void* devPtr) {
  cudaError_t status = cudaFreeAsync(devPtr, 0);
  if (status != cudaSuccess) {
    std::cerr << "cudaFree failed: " << cudaGetErrorString(status) << std::endl;
    exit(1);
  }
}

unsigned int blocks(Count size, unsigned int threads) {
  return size / threads + (size % threads != 0);
}

__device__ __forceinline__ Count thread_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

void print_last_cuda_error(const char* file, int line, const char* func) {
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    printf("Cuda error at %s:%d (%s): %s (code %d)\n", file, line, func, cudaGetErrorString(err),
           static_cast<int>(err));
  } else {
    printf("No cuda error detected at %s:%d (%s)\n", file, line, func);
  }
}

template <typename in_T, typename out_T>
void exclusive_sum(in_T vector, out_T output, Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, vector, output, size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, vector, output, size);
  device_free(d_temp_storage);
}

template <typename in_T, typename out_T>
void inclusive_sum(in_T vector, out_T output, Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes, vector, output, size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes, vector, output, size);
  device_free(d_temp_storage);
}

template <typename T>
__global__ void finalize_sum(T* output, T* last, Count size) {
  if (threadIdx.x == 0 && blockIdx.x == 0) output[size] = output[size - 1] + last[0];
}

// Output will be "0,inclusive_sum", so output should have size+1
// Safe for in-place operations
template <typename in_T, typename out_T>
// vector can be an ITERATOR or a pointer. output will always be a pointer
void complete_sum(in_T vector, out_T* output, Count size) {
  out_T* d_last;
  device_alloc(&d_last, sizeof(out_T));
  thrust::copy_n(thrust::device, vector + size - 1, 1, d_last);  // Works for pointer and also iterator
  exclusive_sum(vector, output, size);
  finalize_sum<<<1, 1>>>(output, d_last, size);
  device_free(d_last);
}

template <typename in_T, typename out_T, typename mask_T>
Count device_select_flagged(in_T d_in, out_T d_out, mask_T d_mask, Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  Count* d_num_selected = nullptr;
  device_alloc(&d_num_selected, sizeof(Count));

  cudaError_t cuda_status =
      cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes, d_in, d_mask, d_out, d_num_selected, size);
  if (cuda_status != cudaSuccess) {
    std::cerr << "error: " << cudaGetErrorString(cuda_status) << std::endl;
    exit(1);
  }
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cuda_status =
      cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes, d_in, d_mask, d_out, d_num_selected, size);
  if (cuda_status != cudaSuccess) {
    std::cerr << "error: " << cudaGetErrorString(cuda_status) << std::endl;
    exit(1);
  }
  Count h_count;
  cudaMemcpy(&h_count, d_num_selected, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(d_temp_storage);
  device_free(d_num_selected);
  return h_count;
}

__device__ Mask lookup_lower(Vertex row, Count begin, Count end, const Vertex* rows, const Mask* masks) {
  if (begin == end || row > rows[end - 1]) return 0;
  // Use a uniform step count for the active lanes in each column.
  Count at = begin;
  for (Count span = end - begin; span > 1; span = (span + 1) / 2) {
    const Count mid = at + span / 2;
    if (mid < end && rows[mid] <= row) at = mid;
  }
  return rows[at] == row ? masks[at] : 0;
}

template <typename A, typename B, typename C>
__device__ A binary_search_bounds(A idx_start,
                                  A idx_end,  // exclusive (just pass len(values) in many cases)
                                  B* values, C target) {
  while (idx_start < idx_end) {
    A middle_point = idx_start + (idx_end - idx_start) / 2;
    if (values[middle_point] <= target)
      idx_start = middle_point + 1;
    else
      idx_end = middle_point;
  }
  return idx_start - 1;
}

struct EdgeChunk {
  std::vector<PackedEdge> edges;
  uint64_t entries = 0;
};

// Each worker owns lines whose first byte lies in [begin, end). File offsets
// advance by line length to avoid a tellg() system call on every entry.
EdgeChunk read_chunk(const std::string& path, std::streamoff begin, std::streamoff end,
                     Vertex rows, size_t reserve) {
  // Use large reads on shared filesystems. The buffer must outlive the stream.
  std::vector<char> buffer(512 * 1024);
  std::ifstream file;
  file.rdbuf()->pubsetbuf(buffer.data(), buffer.size());
  file.open(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path);
  file.seekg(begin - 1);
  file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  std::streamoff offset = file.tellg();
  EdgeChunk chunk;
  chunk.edges.reserve(reserve);
  std::string line;
  while (offset >= 0 && offset < end && std::getline(file, line)) {
    offset += line.size() + 1;
    const char* pos = line.data();
    const char* last = pos + line.size();
    auto space = [](char c) { return c == ' ' || c == '\t' || c == '\r'; };
    while (pos != last && space(*pos)) ++pos;
    if (pos == last || *pos == '%') continue;
    auto read_vertex = [&]() -> Vertex {
      uint64_t id;
      auto [next, error] = std::from_chars(pos, last, id);
      if (error != std::errc{} || id == 0 || id > rows || (next != last && !space(*next)))
        throw std::runtime_error("invalid vertex ID near byte " + std::to_string(offset));
      pos = next;
      while (pos != last && space(*pos)) ++pos;
      return static_cast<Vertex>(id - 1);
    };
    Vertex r = read_vertex();
    Vertex c = read_vertex();
    ++chunk.entries;
    if (r == c) continue;
    if (r < c) std::swap(r, c);
    chunk.edges.push_back((PackedEdge{c} << 32) | r);
  }
  if (file.bad()) throw std::runtime_error("error reading " + path);
  return chunk;
}

Count read_mtx(const std::string& path, std::vector<EdgeChunk>& chunks) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open " + path);
  const std::streamoff length = file.tellg();
  file.seekg(0);
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty() && line.front() != '%') break;
  }
  uint64_t rows, cols, entries;
  std::istringstream header(line);
  if (!(header >> rows >> cols >> entries) || rows != cols || rows == 0)
    throw std::runtime_error("expected a nonempty square Matrix Market matrix");
  if (rows > max_dimension)
    throw std::runtime_error("matrix dimension exceeds the padded 32-bit limit of " + std::to_string(max_dimension));
  N = static_cast<Vertex>((rows + 31) / 32 * 32);

  const std::streamoff begin = file.eof() ? length : static_cast<std::streamoff>(file.tellg());
  const std::streamoff bytes = length - begin;
  cpu_set_t cpus;
  const int available = sched_getaffinity(0, sizeof(cpus), &cpus) == 0 ? CPU_COUNT(&cpus) : 1;
  const int workers = std::min<std::streamoff>({16, available, 1 + bytes / (8 << 20)});
  // Byte ranges rarely contain equal numbers of entries.
  const size_t average = entries <= max_edges ? entries / workers : 0;
  const size_t reserve = workers == 1 ? average : average + average / 10;
  std::vector<std::future<EdgeChunk>> jobs;
  for (int i = 0; i < workers; ++i) {
    const auto policy = workers == 1 ? std::launch::deferred : std::launch::async;
    jobs.push_back(std::async(policy, read_chunk, path, begin + bytes * i / workers,
                              begin + bytes * (i + 1) / workers, static_cast<Vertex>(rows), reserve));
  }
  uint64_t seen = 0, nnz = 0;
  for (auto& job : jobs) {
    chunks.push_back(job.get());
    seen += chunks.back().entries;
    nnz += chunks.back().edges.size();
  }
  if (seen != entries) throw std::runtime_error("entry count differs from Matrix Market header");
  if (nnz > max_edges)
    throw std::runtime_error("too many non-loop entries for CUB DeviceSelect (maximum " +
                             std::to_string(max_edges) + ")");
  return static_cast<Count>(nnz);
}

struct Config {
  std::string input_file;
};

std::string get_usage(const char* program_name) {
  return std::string("Usage: ") + program_name +
         " -i <input_file>\n"
         "Options:\n"
         "  -i <input_file>    Path to the input file (required)\n";
}

Config program_options(int argc, char* argv[]) {
  Config config;

  if (argc == 1) {
    fprintf(stderr, "%s", get_usage(argv[0]).c_str());
    std::exit(EXIT_FAILURE);
  }

  int opt;
  while ((opt = getopt(argc, argv, "i:")) != -1) {
    switch (opt) {
      case 'i':
        config.input_file = optarg;
        break;
      case '?':  // unknown option
      default:
        fprintf(stderr, "Error: unknown option or missing argument\n");
        fprintf(stderr, "%s", get_usage(argv[0]).c_str());
        std::exit(EXIT_FAILURE);
    }
  }

  // Check that required input file was provided
  if (config.input_file.empty()) {
    fprintf(stderr, "Error: input file is required (-i option)\n");
    fprintf(stderr, "%s", get_usage(argv[0]).c_str());
    std::exit(EXIT_FAILURE);
  }
  if (optind < argc) {
    fprintf(stderr, "Warning: extra arguments ignored\n");
  }

  return config;
}

// Move the five within-mask bits below the row. This lets CUB sort
// one 64-bit key instead of moving a separate mask on every radix pass.
__global__ void build_lower(const PackedEdge* edges, GlobalIndex* keys, Count size) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const PackedEdge edge = edges[idx];
  const Vertex c = edge >> 32;
  keys[idx] = (PackedEdge{c & ~31u} << 32) | (PackedEdge{static_cast<Vertex>(edge)} << 5) | (c & 31);
}

struct LowerKey {
  __device__ GlobalIndex operator()(GlobalIndex key) const { return key >> 5; }
};

struct LowerMask {
  __device__ Mask operator()(GlobalIndex key) const { return Mask{1} << (31 - (key & 31)); }
};

__global__ void build_upper(const PackedEdge* edges, GlobalIndex* keys, Mask* masks, Vertex* rows, Count size) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const PackedEdge edge = edges[idx];
  const Vertex r = static_cast<Vertex>(edge);
  keys[idx] = edge >> 5;
  masks[idx] = Mask{1} << (31 - r % 32);
  rows[idx] = r;
}

template <typename T>
__host__ Count unique(T*& d_in, Count num_items) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;

  T* d_out;
  device_alloc(&d_out, num_items * sizeof(T));
  Count* d_num_selected;
  device_alloc(&d_num_selected, sizeof(Count));

  cub::DeviceSelect::Unique(d_temp_storage, temp_storage_bytes, d_in, d_out, d_num_selected, num_items);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceSelect::Unique(d_temp_storage, temp_storage_bytes, d_in, d_out, d_num_selected, num_items);
  device_free(d_temp_storage);
  device_free(d_in);
  d_in = d_out;

  Count h_count;
  cudaMemcpy(&h_count, d_num_selected, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(d_num_selected);
  return h_count;
}

template <typename T>
__host__ void radix_sort(T*& input, const Count size, int first_bit = 0) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  // Only the occupied bits of the high vertex ID participate in sorting.
  const int end_bit = 64 - __builtin_clz(N - 1);
  T* output;
  device_alloc(&output, size * sizeof(T));

  cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, input, output, size, first_bit, end_bit);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, input, output, size, first_bit, end_bit);

  device_free(input);
  device_free(d_temp_storage);

  input = output;
}

struct Or_Custom {
  template <typename T>
  __device__ __forceinline__ T operator()(const T& a, const T& b) const {
    return a | b;
  }
};

struct Popc_Custom {
  template <typename T>
  __device__ T operator()(const T& a) const {
    return __popc(a);
  }
};

template <typename keysinputiteratort, typename valuesinputiteratort, typename reductionopt>
__host__ std::tuple<GlobalIndex*, Mask*, Count> reduce_by_key(keysinputiteratort d_keys_in,
                                                                  valuesinputiteratort d_values_in, Count size,
                                                                  reductionopt reduction_op) {
  GlobalIndex* d_keys_out;
  Mask* d_values_out;
  Count* d_num_runs_out;
  device_alloc(&d_keys_out, size * sizeof(GlobalIndex));
  device_alloc(&d_values_out, size * sizeof(Mask));
  device_alloc(&d_num_runs_out, sizeof(Count));
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  cub::DeviceReduce::ReduceByKey(d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, d_values_in, d_values_out,
                                 d_num_runs_out, reduction_op, size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceReduce::ReduceByKey(d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, d_values_in, d_values_out,
                                 d_num_runs_out, reduction_op, size);
  device_free(d_temp_storage);
  // send d_num_runs out to host
  Count num_runs_out;
  cudaMemcpy(&num_runs_out, d_num_runs_out, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(d_num_runs_out);
  return {d_keys_out, d_values_out, num_runs_out};
}

template <typename ReductionOpt>
__host__ Count compress_mask(GlobalIndex*& global_idxs, Mask*& d_mask_l, const Count size,
                                ReductionOpt reduction_op) {
  auto [global_idxs_out, d_mask_lout, num_runs_out] = reduce_by_key(global_idxs, d_mask_l, size, reduction_op);

  device_free(global_idxs);
  device_free(d_mask_l);
  d_mask_l = d_mask_lout;
  global_idxs = global_idxs_out;

  return num_runs_out;
}

__global__ void unpack_lower(const GlobalIndex* keys, Vertex* rows, Count* histogram, Count size) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const GlobalIndex key = keys[idx];
  rows[idx] = static_cast<Vertex>(key);
  atomicAdd(&histogram[key >> 32], 1);
}

struct UpperRow {
  __device__ Vertex operator()(GlobalIndex x) const { return x >> 27; }
};

__global__ void unpack_upper(const GlobalIndex* keys, Vertex* cols, Count size) {
  const Count idx = thread_index();
  if (idx < size) cols[idx] = keys[idx] & ((1u << 27) - 1);
}

// Every mask contributes at least one warp. Sampling the prefix sum every
// 32 warps bounds each inverse lookup to 32 adjacent masks (one warp load).
__global__ void sample_rows(const WarpCount* offsets, Count size, Count* samples, Count n) {
  const Count idx = thread_index();
  if (idx < n) samples[idx] = binary_search_bounds(0u, size, offsets, WarpCount{idx} * 32);
}

// All inputs shared by a warp in one aligned load.
struct alignas(16) MaskWork {
  Mask mask;
  Vertex column;
  Count begin, end;
};

__global__ void compute_binary_popcount_mma_9(
    const MaskWork* work, const Mask* d_mask_l, const Vertex* d_col_id_l,
    const Count* d_set_ptr_l, const Vertex* d_idxs, TriangleCount* d_result,
    Count compressed_size_u, const WarpCount* d_n_blocks_per_row, WarpCount total_num_warps,
    const Count* samples) {
  const WarpCount real_idx = 4 * WarpCount{blockIdx.x} + threadIdx.y;
  const WarpCount idx = min(real_idx, total_num_warps - 1);
  const Count base = samples[idx / 32];
  const Count candidate = base + threadIdx.x;
  const bool before = candidate < compressed_size_u && d_n_blocks_per_row[candidate] <= idx;
  const Count row = base + __popc(__ballot_sync(0xffffffff, before)) - 1;
  const MaskWork task = work[row];
  const WarpCount remaining = d_n_blocks_per_row[row + 1] - idx;

  __align__(16) __shared__ Mask dA[32];
  __align__(16) __shared__ Mask dB[4 * 32];
  __align__(16) __shared__ int32_t dD[4 * 64];

  // Fill dA
  if (threadIdx.x < 8)
    dA[4 * threadIdx.x + threadIdx.y] = (threadIdx.x == 0 && real_idx == idx) ? task.mask : 0;

  // Count groups of 32 from the end. Unsigned underflow in the first
  // partial group produces a large index rejected by the upper bound.
  const WarpCount idxx = task.end + threadIdx.x - 32 * remaining;
  const unsigned int unrolled_id = 32 * (threadIdx.x / 8) + 4 * (threadIdx.x % 8) + threadIdx.y;
  Mask value = 0;
  if (task.begin <= idxx && idxx < task.end && real_idx == idx) {
    const Vertex id = d_idxs[idxx];
    const Vertex c = task.column;
    value = lookup_lower(id, d_set_ptr_l[c], d_set_ptr_l[c + 1], d_col_id_l, d_mask_l);
  }
  dB[unrolled_id] = value;
  __syncthreads();

  asm volatile(
      R"(
                        // Execute tensor core
                        .reg .b32 a, b, c<2>, d<2>;
                        mov.b32 c0, 0;
                        mov.b32 c1, 0;
                        wmma.load.a.sync.aligned.m8n8k128.shared.row.b1 {a}, [%0];
                        wmma.load.b.sync.aligned.m8n8k128.shared.col.b1 {b}, [%1];
                        wmma.mma.and.popc.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32 {d0,d1}, {a}, {b}, {c0,c1};

                        // Store to dD
                        wmma.store.d.sync.aligned.m8n8k128.shared.row.s32 [%2], {d0,d1};
        )"
      :
      : "l"(dA), "l"(dB + 32 * threadIdx.y), "l"(dD + 64 * threadIdx.y)
      : "memory");
  __syncthreads();

  if (threadIdx.y == 0) {
    uint32_t val = dD[threadIdx.x % 8 + (threadIdx.x / 8) * 64];
    val = __reduce_add_sync(0xffffffff, val);
    if (threadIdx.x == 0) {
      atomicAdd(d_result, static_cast<TriangleCount>(val));
    }
  }
}

template <typename out_T>
__global__ void flag_non_singletons(const PackedEdge* d_in, out_T* d_mask, const Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    if (size == 1)
      d_mask[idx] = false;
    else if (idx == 0)
      d_mask[idx] = (d_in[idx] >> 32) == (d_in[idx + 1] >> 32);
    else if (idx == (size - 1))
      d_mask[idx] = (d_in[idx - 1] >> 32) == (d_in[idx] >> 32);
    else
      d_mask[idx] = ((d_in[idx - 1] >> 32) == (d_in[idx] >> 32)) || ((d_in[idx] >> 32) == (d_in[idx + 1] >> 32));
  }
}

template <typename T>
__host__ Count run_length_encode(T d_input, Count*& d_counts_out, const Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  Vertex* d_unique_temp;
  Count* d_num_runs_temp;
  device_alloc(&d_unique_temp, size * sizeof(Vertex));
  device_alloc(&d_num_runs_temp, sizeof(Count));
  cub::DeviceRunLengthEncode::Encode(d_temp_storage, temp_storage_bytes, d_input, d_unique_temp, d_counts_out,
                                     d_num_runs_temp, size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceRunLengthEncode::Encode(d_temp_storage, temp_storage_bytes, d_input, d_unique_temp, d_counts_out,
                                     d_num_runs_temp, size);
  Count num_runs;
  cudaMemcpy(&num_runs, d_num_runs_temp, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(d_temp_storage);
  device_free(d_unique_temp);
  device_free(d_num_runs_temp);
  return num_runs;
}

__global__ void gather_popc_array(Count* popc_array, WarpCount* popc_long, Count* d_set_ptr_u, Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    popc_array[idx] = static_cast<Count>(popc_long[d_set_ptr_u[idx]]);
  }
}

__global__ void build_work(WarpCount* offsets, const Count* row_ptr, const Count* row_end,
                           Count num_rows, const Mask* masks, const Vertex* columns, MaskWork* work, Count size) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const Count i = binary_search_bounds(0u, num_rows, row_ptr, idx);
  // Earlier groups contain smaller IDs, so they cannot close a triangle
  // with an edge from this mask. Keep only the suffix starting at this group.
  const Count begin = static_cast<Count>(offsets[idx]);
  const Count end = row_end[i + 1];
  work[idx] = {masks[idx], columns[idx], begin, end};
  offsets[idx] = (end - begin + 31) / 32;
}

void print_summary(const Config& config, uint64_t total_num_blocks, float ms_preprocessing, float ms,
                   TriangleCount triangle_count) {
  printf(
      "============================================================\n"
      "                 Triangle Counting Summary\n"
      "============================================================\n"
      "Graph              : %s\n"
      "Blocks of threads  : %" PRIu64 "\n"
      "Preprocessing (ms) : %.3f\n"
      "Kernel (ms)        : %.3f\n"
      "Triangles          : %llu\n"
      "============================================================\n",
      config.input_file.c_str(), total_num_blocks, ms_preprocessing, ms, triangle_count);
}

void count_triangles(const std::vector<EdgeChunk>& chunks, Count nnz, const Config& config, bool print_info) {
  if (nnz == 0) {
    if (print_info) print_summary(config, 0, 0, 0, 0);
    return;
  }
  PackedEdge* d_cols_rows_zipped;
  device_alloc(&d_cols_rows_zipped, nnz * sizeof(PackedEdge));
  size_t offset = 0;
  for (const auto& chunk : chunks) {
    if (chunk.edges.empty()) continue;
    cudaMemcpy(d_cols_rows_zipped + offset, chunk.edges.data(), chunk.edges.size() * sizeof(PackedEdge),
               cudaMemcpyHostToDevice);
    offset += chunk.edges.size();
  }

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  radix_sort(d_cols_rows_zipped, nnz);
  nnz = unique(d_cols_rows_zipped, nnz);

  GlobalIndex* global_idxs;
  device_alloc(&global_idxs, nnz * sizeof(GlobalIndex));

  // -------- MATRIX L -------- //
  build_lower<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, global_idxs, nnz);
  radix_sort(global_idxs, nnz, 5);
  auto [lower_keys, d_mask_l, compressed_size_l] = reduce_by_key(
      thrust::make_transform_iterator(global_idxs, LowerKey{}),
      thrust::make_transform_iterator(global_idxs, LowerMask{}), nnz, Or_Custom{});
  device_free(global_idxs);
  global_idxs = lower_keys;
  // create d_row_id_l
  Vertex* d_row_id_l;
  device_alloc(&d_row_id_l, compressed_size_l * sizeof(Vertex));
  // create d_set_ptr_l
  Count* d_set_ptr_l;
  device_alloc(&d_set_ptr_l, (N / 32 + 1) * sizeof(Count));
  cudaMemset(d_set_ptr_l, 0, (N / 32 + 1) * sizeof(Count));
  unpack_lower<<<blocks(compressed_size_l, 256), 256>>>(global_idxs, d_row_id_l, d_set_ptr_l + 1, compressed_size_l);
  inclusive_sum(d_set_ptr_l + 1, d_set_ptr_l + 1, N / 32);

  // Rows with fewer than two neighbors cannot close a triangle.
  uint8_t* d_mask;
  device_alloc(&d_mask, nnz * sizeof(uint8_t));
  flag_non_singletons<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, d_mask, nnz);
  PackedEdge* d_cols_rows_zipped_short;
  device_alloc(&d_cols_rows_zipped_short, nnz * sizeof(PackedEdge));
  nnz = device_select_flagged(d_cols_rows_zipped, d_cols_rows_zipped_short, d_mask, nnz);
  device_free(d_mask);
  device_free(d_cols_rows_zipped);
  d_cols_rows_zipped = d_cols_rows_zipped_short;

  // No remaining row can form a triangle. Avoid size - 1 in complete_sum.
  if (nnz == 0) {
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float elapsed = 0;
    cudaEventElapsedTime(&elapsed, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    device_free(d_cols_rows_zipped);
    device_free(global_idxs);
    device_free(d_mask_l);
    device_free(d_row_id_l);
    device_free(d_set_ptr_l);
    if (print_info) print_summary(config, 0, elapsed, 0, 0);
    return;
  }

  // -------- MATRIX U -------- //
  // Create d_mask_u
  Mask* d_mask_u;
  device_alloc(&d_mask_u, nnz * sizeof(Mask));
  Vertex* d_idxs;
  device_alloc(&d_idxs, nnz * sizeof(Vertex));
  // Stable selection preserves packed edge order. Right-shifting by five
  // preserves it too, so equal upper keys are already consecutive.
  build_upper<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, global_idxs, d_mask_u, d_idxs, nnz);
  device_free(d_cols_rows_zipped);
  const Count compressed_size_u = compress_mask(global_idxs, d_mask_u, nnz, Or_Custom{});
  // Create d_col_id_u
  Vertex* d_col_id_u;
  device_alloc(&d_col_id_u, compressed_size_u * sizeof(Vertex));
  unpack_upper<<<blocks(compressed_size_u, 256), 256>>>(global_idxs, d_col_id_u, compressed_size_u);  // Compressed cols
  // Create d_set_ptr_u
  Count* d_set_ptr_u;
  // One offset per nonempty row plus the sentinel, even for sparse high-ID graphs.
  device_alloc(&d_set_ptr_u, (std::min(N, compressed_size_u) + 1) * sizeof(Count));
  const Count non_zero_rows = run_length_encode(
      thrust::make_transform_iterator(global_idxs, UpperRow{}), d_set_ptr_u, compressed_size_u);
  device_free(global_idxs);
  complete_sum(d_set_ptr_u, d_set_ptr_u, non_zero_rows);

  WarpCount* popc_long;
  device_alloc(&popc_long, (compressed_size_u + 1) * sizeof(WarpCount));
  complete_sum(thrust::make_transform_iterator(d_mask_u, Popc_Custom()), popc_long, compressed_size_u);
  // Create popc_array
  Count* popc_array;
  device_alloc(&popc_array, (non_zero_rows + 1) * sizeof(Count));
  gather_popc_array<<<blocks(non_zero_rows + 1, 256), 256>>>(popc_array, popc_long, d_set_ptr_u, non_zero_rows + 1);
  MaskWork* work;
  device_alloc(&work, compressed_size_u * sizeof(MaskWork));
  build_work<<<blocks(compressed_size_u, 256), 256>>>(popc_long, d_set_ptr_u, popc_array, non_zero_rows,
                                                     d_mask_u, d_col_id_u, work, compressed_size_u);
  device_free(d_mask_u);
  device_free(d_col_id_u);
  device_free(d_set_ptr_u);
  device_free(popc_array);
  complete_sum(popc_long, popc_long, compressed_size_u);
  WarpCount* d_n_blocks_per_row = popc_long;
  WarpCount total_num_warps;
  cudaMemcpy(&total_num_warps, d_n_blocks_per_row + compressed_size_u, sizeof(WarpCount), cudaMemcpyDeviceToHost);
  uint64_t total_num_blocks = (total_num_warps + 3ULL) / 4ULL;  // A block will be 4 warps

  if (total_num_blocks > INT_MAX) throw std::logic_error("Grid size exceeds INT_MAX");
  const Count num_samples = static_cast<Count>((total_num_warps + 31) / 32);
  Count* samples;
  device_alloc(&samples, num_samples * sizeof(Count));
  sample_rows<<<blocks(num_samples, 256), 256>>>(d_n_blocks_per_row, compressed_size_u, samples, num_samples);

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms_preprocessing = 0.0f;
  cudaEventElapsedTime(&ms_preprocessing, start, stop);

  TriangleCount triangle_count = 0, *d_result;
  device_alloc(&d_result, sizeof(TriangleCount));
  cudaMemset(d_result, 0, sizeof(TriangleCount));

  dim3 threadsPerBlock(32, 4);

  cudaEventRecord(start);
  if (total_num_blocks > 0) {
    compute_binary_popcount_mma_9<<<static_cast<unsigned int>(total_num_blocks), threadsPerBlock>>>(
        work, d_mask_l, d_row_id_l, d_set_ptr_l, d_idxs, d_result,
        compressed_size_u, d_n_blocks_per_row, total_num_warps, samples);
  }
  cudaEventRecord(stop);
  const cudaError_t status = cudaEventSynchronize(stop);
  if (status != cudaSuccess) {
    std::cerr << "Triangle kernel failed: " << cudaGetErrorString(status) << '\n';
    std::exit(EXIT_FAILURE);
  }
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  device_free(work);
  device_free(d_idxs);
  device_free(d_mask_l);
  device_free(d_row_id_l);
  device_free(d_set_ptr_l);
  device_free(d_n_blocks_per_row);
  device_free(samples);

  cudaMemcpy(&triangle_count, d_result, sizeof(TriangleCount), cudaMemcpyDeviceToHost);
  device_free(d_result);
  cudaDeviceSynchronize();

  if (print_info) {
    print_summary(config, total_num_blocks, ms_preprocessing, ms, triangle_count);
    print_last_cuda_error(__FILE__, __LINE__, __func__);
  }
}

// Grow on demand during warmup and reuse the pool for the measured run.
void configure_memory_pool() {
  cudaMemPool_t mempool;
  cudaDeviceGetDefaultMemPool(&mempool, 0);
  uint64_t threshold = UINT64_MAX;
  cudaMemPoolSetAttribute(mempool, cudaMemPoolAttrReleaseThreshold, &threshold);
}

int main(int argc, char* argv[]) {
  std::cout << "Thrust version: " << THRUST_MAJOR_VERSION << "." << THRUST_MINOR_VERSION << "."
            << THRUST_SUBMINOR_VERSION << std::endl;
  std::cout << "CUB version: " << CUB_VERSION << std::endl;

  Config config = program_options(argc, argv);
  std::cout << "Reading data from " << config.input_file << "...\n";
  // Overlap CUDA context creation with file I/O.
  auto context = std::async(std::launch::async, [] { return cudaFree(nullptr); });
  std::vector<EdgeChunk> chunks;
  Count nnz;
  try {
    nnz = read_mtx(config.input_file, chunks);
  } catch (const std::exception& error) {
    std::cerr << "Input error: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  const cudaError_t status = context.get();
  if (status != cudaSuccess) {
    std::cerr << "CUDA initialization failed: " << cudaGetErrorString(status) << '\n';
    return EXIT_FAILURE;
  }
  configure_memory_pool();

  // Warmup
  count_triangles(chunks, nnz, config, false);

  // Benchmark
  cudaProfilerStart();
  count_triangles(chunks, nnz, config, true);
  cudaProfilerStop();

  return 0;
}
