#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/version.cuh>
#include <thrust/iterator/counting_iterator.h>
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
void inclusive_sum(in_T vector, out_T output, Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes, vector, output, size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes, vector, output, size);
  device_free(d_temp_storage);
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

// Within each column, split the remaining vertex range into sorted buckets.
__device__ Count bucket(Vertex id, Vertex col, Count first, Count last, Vertex n) {
  const Vertex base = col << 5;
  // Every row in this column lies in [base, n). Normalize that interval
  // with a power-of-two shift. The monotone map preserves sorted runs,
  // and the high product always lies in [0, last - first).
  return first + __umulhi((id - base) << __clz(n - base), last - first);
}

__global__ void index_lower(const GlobalIndex* keys, const Count* ptr, Count* directory, Count size, Vertex n) {
  const Count i = thread_index();
  if (i >= size) return;
  const GlobalIndex key = keys[i];
  const Vertex col = key >> 32;
  atomicAdd(directory + bucket(static_cast<Vertex>(key), col, ptr[col], ptr[col + 1], n), 1);
}

__device__ Mask lookup_lower(Vertex row, Count begin, Count end, const Vertex* rows, const Mask* masks) {
  if (begin == end) return 0;
  // Narrow the sorted range, then verify the exact row even for a one-entry bucket.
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

template <bool indexed>
__global__ void compute_binary_popcount_mma_9(
    const MaskWork* work, const Mask* d_mask_l, const Vertex* d_col_id_l,
    const Count* d_set_ptr_l, const Vertex* d_idxs, TriangleCount* d_result,
    Count compressed_size_u, const WarpCount* d_n_blocks_per_row, WarpCount total_num_warps,
    const Count* samples, const Count* directory, Vertex n) {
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
    const Count first = d_set_ptr_l[c], last = d_set_ptr_l[c + 1];
    if constexpr (!indexed) {
      if (first < last && id <= d_col_id_l[last - 1])
        value = lookup_lower(id, first, last, d_col_id_l, d_mask_l);
    } else if (first < last) {
      const Count b = bucket(id, c, first, last, n);
      value = lookup_lower(id, directory[b], directory[b + 1], d_col_id_l, d_mask_l);
    }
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
    if (threadIdx.x == 0 && val != 0) {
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

// Read compressed keys backwards. Mark the last slice of each row with its
// exclusive neighbor offset. A prefix minimum propagates it to earlier slices.
struct RowBoundary {
  const GlobalIndex* keys;
  const Count* ends;
  Count size;

  __device__ Count operator()(Count reverse_idx) const {
    const Count i = size - 1 - reverse_idx;
    return i + 1 == size || (keys[i] >> 27) != (keys[i + 1] >> 27) ? ends[i] : UINT32_MAX;
  }
};

void scan_row_ends(RowBoundary boundary, Count* reversed) {
  auto input = thrust::make_transform_iterator(thrust::make_counting_iterator(0u), boundary);
  void* temp = nullptr;
  size_t bytes = 0;
  cub::DeviceScan::InclusiveScan(temp, bytes, input, reversed, cub::Min{}, boundary.size);
  device_alloc(&temp, bytes);
  cub::DeviceScan::InclusiveScan(temp, bytes, input, reversed, cub::Min{}, boundary.size);
  device_free(temp);
}

__global__ void build_work(WarpCount* offsets, const Count* ends, const Count* reversed,
                           const Mask* masks, const GlobalIndex* keys, MaskWork* work, Count size,
                           const Count* lower_ptr, const Vertex* lower_rows, const Vertex* neighbors) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const Vertex col = keys[idx] & ((1u << 27) - 1);
  // A triangle needs i < j < k. The first neighbor of this slice cannot be k.
  const Count begin = (idx == 0 ? 0 : ends[idx - 1]) + 1;
  Count end = reversed[size - 1 - idx];
  // Only pay for the upper bound when it could save a whole warp.
  if (end - begin > 32) {
    const Count first = lower_ptr[col], last = lower_ptr[col + 1];
    if (first == last) {
      end = begin;
    } else {
      const Vertex limit = lower_rows[last - 1];
      if (neighbors[end - 1] > limit) {
        Count lo = begin, hi = end;
        while (lo < hi) {
          const Count mid = lo + (hi - lo) / 2;
          if (neighbors[mid] <= limit) lo = mid + 1;
          else hi = mid;
        }
        end = lo;
      }
    }
  }
  work[idx] = {masks[idx], col, begin, end};
  // The sampled warp lookup requires a strictly increasing prefix sum.
  offsets[idx + 1] = max(1u, (end - begin + 31) / 32);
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

enum class Ordering { original, slices, vertices };

// Use a bounded sample of raw edges. Degree estimates affect scheduling only:
// reversing or duplicating edges never changes the later simple graph.
constexpr Count sample_limit = 65536;
constexpr Count max_bins = 8192;

__global__ void sample_endpoints(const PackedEdge* edges, Count size, Count n, Count bins,
                                 Count samples, Count* histogram) {
  const Count i = thread_index();
  if (i >= samples) return;
  const Count pos = uint64_t{i} * size / samples;
  const PackedEdge edge = edges[pos];
  const Vertex a = edge >> 32, b = static_cast<Vertex>(edge);
  atomicAdd(histogram + (uint64_t{a} * bins) / n, 1u);
  atomicAdd(histogram + (uint64_t{b} * bins) / n, 1u);
  if (b - a < 1024) atomicAdd(histogram + bins, 1u);
  // Adjacent edges sharing an upper or lower bitmap indicate existing locality.
  if (pos + 1 < size) {
    const PackedEdge delta = edge ^ edges[pos + 1];
    if ((delta >> 5) == 0 || (delta & ~(PackedEdge{31} << 32)) == 0)
      atomicAdd(histogram + bins + 1, 1u);
  }
}

// Compare the number of same-bin endpoint pairs to its expectation under
// uniform IDs. The two extra counters measure short edges and adjacent
// edges sharing a bitmap. These thresholds are performance heuristics.
__global__ void choose_order(const Count* histogram, Count bins, Count samples, Vertex n, Ordering* result) {
  using Sum = cub::BlockReduce<uint64_t, 256>;
  __shared__ typename Sum::TempStorage storage;
  uint64_t pairs = 0;
  for (Count i = threadIdx.x; i < bins; i += blockDim.x) {
    const uint64_t f = histogram[i];
    pairs += f * (f - 1);
  }
  pairs = Sum(storage).Sum(pairs);
  if (threadIdx.x == 0) {
    const double endpoints = 2.0 * samples;
    const double width = n / bins;
    const double uniform = (bins * width * width + (n % bins) * (2 * width + 1)) / (double(n) * n);
    const double skew = double(pairs) / (endpoints * (endpoints - 1) * uniform);
    if (skew < 1.05 || (histogram[bins + 1] > samples / 2 && histogram[bins] < samples / 8))
      *result = Ordering::original;
    else if (n >= 16384 && histogram[bins] * 8 >= samples)
      *result = Ordering::slices;
    else
      *result = Ordering::vertices;
  }
}

Ordering select_order(const PackedEdge* edges, Count size) {
  if (N > size || size < 4096) return Ordering::original;
  const Count samples = std::min(size, sample_limit);
  const Count bins = std::min(N, max_bins);
  Count* histogram;
  Ordering* result;
  device_alloc(&histogram, (bins + 2) * sizeof(Count));
  device_alloc(&result, sizeof(Ordering));
  cudaMemset(histogram, 0, (bins + 2) * sizeof(Count));
  sample_endpoints<<<blocks(samples, 256), 256>>>(edges, size, N, bins, samples, histogram);
  choose_order<<<1, 256>>>(histogram, bins, samples, N, result);
  Ordering ordering;
  const auto status = cudaMemcpy(&ordering, result, sizeof(ordering), cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  device_free(result);
  device_free(histogram);
  return ordering;
}

__device__ void add_degree(Count* degree, Vertex v) {
  const unsigned peers = __match_any_sync(__activemask(), v);
  if (threadIdx.x % 32 == __ffs(peers) - 1) atomicAdd(degree + v, __popc(peers));
}

__global__ void degrees(const PackedEdge* edges, Count size, Count* degree, unsigned shift) {
  const Count i = thread_index();
  if (i >= size) return;
  const PackedEdge edge = edges[i];
  add_degree(degree, (edge >> 32) >> shift);
  add_degree(degree, static_cast<Vertex>(edge) >> shift);
}

__global__ void bucket_degree(Count* degree, Vertex* ids, Count n, unsigned shift) {
  const Count i = thread_index();
  if (i >= n) return;
  ids[i] = i;
  const unsigned bits = 32 - __clz(degree[i]);
  // Six radix bits suffice. Keep wider bins for whole slices to preserve locality.
  degree[i] = (shift || bits < 2) ? bits : 2 * bits - 2 + ((degree[i] >> (bits - 2)) & 1);
}

__global__ void invert(const Vertex* ids, Vertex* rank, Count n) {
  const Count i = thread_index();
  if (i < n) rank[ids[i]] = i;
}

__global__ void relabel(PackedEdge* edges, Count size, const Vertex* rank, unsigned shift) {
  const Count i = thread_index();
  if (i >= size) return;
  const PackedEdge edge = edges[i];
  const Vertex a = edge >> 32, b = static_cast<Vertex>(edge);
  const Vertex mask = (1u << shift) - 1;
  const Vertex x = (rank[a >> shift] << shift) | (a & mask);
  const Vertex y = (rank[b >> shift] << shift) | (b & mask);
  edges[i] = (PackedEdge{min(x, y)} << 32) | max(x, y);
}

// Assign low IDs to low-degree vertices so hubs have fewer outgoing
// neighbors in U. Stable sorting preserves input ID order inside each bin.
// Relabeling whole slices leaves the five within-slice bits unchanged.
void orient(PackedEdge* edges, Count size, Ordering ordering) {
  if (ordering == Ordering::original) return;
  const unsigned shift = ordering == Ordering::slices ? 5 : 0;
  const Count groups = N >> shift;
  Count *degree, *sorted;
  Vertex *ids, *order;
  device_alloc(&degree, groups * sizeof(Count));
  device_alloc(&sorted, groups * sizeof(Count));
  device_alloc(&ids, groups * sizeof(Vertex));
  device_alloc(&order, groups * sizeof(Vertex));
  cudaMemset(degree, 0, groups * sizeof(Count));
  degrees<<<blocks(size, 256), 256>>>(edges, size, degree, shift);
  bucket_degree<<<blocks(groups, 256), 256>>>(degree, ids, groups, shift);
  void* temp = nullptr;
  size_t bytes = 0;
  cub::DeviceRadixSort::SortPairs(temp, bytes, degree, sorted, ids, order, groups, 0, 6);
  device_alloc(&temp, bytes);
  cub::DeviceRadixSort::SortPairs(temp, bytes, degree, sorted, ids, order, groups, 0, 6);
  device_free(temp);
  invert<<<blocks(groups, 256), 256>>>(order, ids, groups);
  relabel<<<blocks(size, 256), 256>>>(edges, size, ids, shift);
  device_free(ids);
  device_free(order);
  device_free(degree);
  device_free(sorted);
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

  const Ordering ordering = select_order(d_cols_rows_zipped, nnz);
  orient(d_cols_rows_zipped, nnz, ordering);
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

  Count* directory = nullptr;
  if (ordering == Ordering::vertices) {
    device_alloc(&directory, (compressed_size_l + 1) * sizeof(Count));
    cudaMemset(directory, 0, (compressed_size_l + 1) * sizeof(Count));
    index_lower<<<blocks(compressed_size_l, 256), 256>>>(global_idxs, d_set_ptr_l, directory + 1, compressed_size_l, N);
    inclusive_sum(directory + 1, directory + 1, compressed_size_l);
  }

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

  // No remaining row can form a triangle.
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
    if (directory) device_free(directory);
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
  Count *ends, *reversed;
  device_alloc(&ends, compressed_size_u * sizeof(Count));
  device_alloc(&reversed, compressed_size_u * sizeof(Count));
  inclusive_sum(thrust::make_transform_iterator(d_mask_u, Popc_Custom{}), ends, compressed_size_u);
  scan_row_ends({global_idxs, ends, compressed_size_u}, reversed);

  MaskWork* work;
  device_alloc(&work, compressed_size_u * sizeof(MaskWork));
  WarpCount* d_n_blocks_per_row;
  device_alloc(&d_n_blocks_per_row, (compressed_size_u + 1) * sizeof(WarpCount));
  cudaMemset(d_n_blocks_per_row, 0, sizeof(WarpCount));
  build_work<<<blocks(compressed_size_u, 256), 256>>>(d_n_blocks_per_row, ends, reversed, d_mask_u,
      global_idxs, work, compressed_size_u, d_set_ptr_l, d_row_id_l, d_idxs);
  device_free(ends);
  device_free(reversed);
  device_free(global_idxs);
  device_free(d_mask_u);
  inclusive_sum(d_n_blocks_per_row + 1, d_n_blocks_per_row + 1, compressed_size_u);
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
    const auto kernel = directory ? compute_binary_popcount_mma_9<true> : compute_binary_popcount_mma_9<false>;
    kernel<<<static_cast<unsigned int>(total_num_blocks), threadsPerBlock>>>(
        work, d_mask_l, d_row_id_l, d_set_ptr_l, d_idxs, d_result,
        compressed_size_u, d_n_blocks_per_row, total_num_warps, samples, directory, N);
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
  if (directory) device_free(directory);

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
