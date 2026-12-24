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
using TriangleCount = unsigned long long;  // CUDA atomicAdd overload
static_assert(sizeof(TriangleCount) == 8);

constexpr Vertex max_dimension = UINT32_MAX - UINT32_MAX % 32;
constexpr Count max_edges = INT_MAX;
// Stripe hot atomic updates across 32 KiB and reduce once per launch.
constexpr Count partial_count = 4096;
constexpr unsigned warps_per_block = 4;
__host__ __device__ constexpr unsigned masks_per_warp(bool indexed) { return indexed ? 1 : 4; }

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

// Reserve roughly seven eighths of each column for direct tail lookups.
// Keep a sparse bucket and its end pointer even in narrow columns.
__device__ Count tail_size(Count size) {
  return size < 3 ? 0 : (size - 2) - (size - 2) / 8;
}

__device__ Count bucket(Vertex id, Vertex col, Count first, Count last, Vertex n) {
  const Vertex base = col << 5;
  const Count tail = tail_size(last - first);
  if (id >= n - tail) return last - (n - id);
  // The shift normalizes [base, n - tail) without overflowing. The high
  // product maps each sorted run to a bin below the final boundary.
  const Count bins = max(1u, last - first - tail - 1);
  return first + __umulhi((id - base) << __clz(n - tail - base), bins);
}

__global__ void index_lower(const GlobalIndex* keys, const Count* ptr, Count* directory, Count size, Vertex n) {
  const Count i = thread_index();
  if (i >= size) return;
  const GlobalIndex key = keys[i];
  const Vertex col = key >> 32;
  atomicAdd(directory + bucket(static_cast<Vertex>(key), col, ptr[col], ptr[col + 1], n), 1);
}

// There is one directory word per compressed entry. Reserve the tail for
// exact masks for the highest IDs. Earlier words are sparse bucket offsets,
// including a final boundary so no lookup crosses into the dense tail.
__global__ void materialize(const GlobalIndex* keys, const Count* ptr, const Count* offsets,
                            const Mask* masks, Count* directory, Count size) {
  const Count i = thread_index();
  if (i >= size) return;
  const Vertex col = keys[i] >> 32;
  const Count last = ptr[col + 1];
  const Count tail = tail_size(last - ptr[col]);
  const Count begin = offsets[i];
  directory[i] = i < last - tail ? begin : (begin < offsets[i + 1] ? masks[begin] : 0u);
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

// Pack [column group | row | lane] into 2*bits. Sorting this key
// makes duplicates adjacent and also prepares the lower bitmap reduction.
__global__ void pack_lower(PackedEdge* edges, Count size, unsigned bits) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const PackedEdge edge = edges[idx];
  const Vertex c = edge >> 32;
  edges[idx] = (PackedEdge{c & ~31u} << bits) | (PackedEdge{static_cast<Vertex>(edge)} << 5) | (c & 31);
}

__global__ void restore_edges(PackedEdge* edges, Count size, unsigned bits) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const PackedEdge key = edges[idx];
  const Vertex c = ((key >> bits) & ~31u) | (key & 31);
  const Vertex r = (key >> 5) & ((PackedEdge{1} << bits) - 1);
  edges[idx] = (PackedEdge{c} << 32) | r;
}

struct LowerKey {
  unsigned bits;
  __device__ GlobalIndex operator()(GlobalIndex key) const {
    const GlobalIndex group = key >> (bits + 5);
    const Vertex row = (key >> 5) & ((PackedEdge{1} << bits) - 1);
    return (group << 32) | row;
  }
};

struct LaneMask {
  __device__ Mask operator()(GlobalIndex key) const { return Mask{1} << (31 - (key & 31)); }
};

struct UpperKey {
  __device__ GlobalIndex operator()(PackedEdge edge) const { return edge >> 5; }
};

__global__ void extract_neighbors(const PackedEdge* edges, Vertex* neighbors, Count size) {
  const Count idx = thread_index();
  if (idx < size) neighbors[idx] = static_cast<Vertex>(edges[idx]);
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

void radix_sort(PackedEdge*& input, Count size, int first_bit, int end_bit) {
  void* temp = nullptr;
  size_t bytes = 0;
  PackedEdge* output;
  device_alloc(&output, size * sizeof(PackedEdge));
  cub::DoubleBuffer<PackedEdge> keys(input, output);
  cub::DeviceRadixSort::SortKeys(temp, bytes, keys, size, first_bit, end_bit);
  device_alloc(&temp, bytes);
  cub::DeviceRadixSort::SortKeys(temp, bytes, keys, size, first_bit, end_bit);
  device_free(keys.Alternate());
  device_free(temp);
  input = keys.Current();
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

__global__ void unpack_lower(const GlobalIndex* keys, Vertex* rows, Count* histogram, Count size) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const GlobalIndex key = keys[idx];
  rows[idx] = static_cast<Vertex>(key);
  atomicAdd(&histogram[key >> 32], 1);
}

struct alignas(16) MaskWork {
  Mask mask;
  Vertex column;
  Count begin, end;
};

// A warp uses four 32-bit words for each 128-bit Tensor Core operand.
// Short searches share a warp across four independent upper masks. With
// degree-ordered vertices a single mask gets all 32 lanes for its longer list.
template <bool indexed>
__global__ void count_masks(const MaskWork* work, const Mask* lower_masks, const Vertex* rows,
                            const Count* ptr, const Vertex* neighbors, TriangleCount* partials,
                            Count size, const Count* directory, Vertex n) {
  constexpr unsigned width = masks_per_warp(indexed);
  const unsigned lane = threadIdx.x;
  const Count index = (blockIdx.x * blockDim.y + threadIdx.y) * width + lane % width;
  const MaskWork task = index < size ? work[index] : MaskWork{};
  const Vertex col = task.column;
  const Count first = ptr[col], last = ptr[col + 1];
  TriangleCount sum = 0;
  // All lanes execute each MMA, including zero-padded lanes on the last tile.
  for (Count i = task.begin + lane / width; __any_sync(0xffffffff, i < task.end); i += 32 / width) {
    Mask value = 0;
    if (i < task.end && first < last) {
      const Vertex id = neighbors[i];
      if constexpr (indexed) {
        if (last - first <= 2) {
          value = lookup_lower(id, first, last, rows, lower_masks);
        } else {
          const Count b = bucket(id, col, first, last, n);
          if (n - id <= tail_size(last - first))
            value = directory[b];
          else
            value = lookup_lower(id, directory[b], directory[b + 1], rows, lower_masks);
        }
      } else if (id <= rows[last - 1]) {
        value = lookup_lower(id, first, last, rows, lower_masks);
      }
    }
    // Every A row repeats the same four masks. Each B column holds four
    // matching lower masks. Lanes 0..3 own the eight results of row zero.
    unsigned d0, d1;
    asm("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1}, {%2}, {%3}, {0, 0};"
        : "=r"(d0), "=r"(d1) : "r"(task.mask), "r"(value));
    sum += d0 + d1;
  }
  sum += __shfl_down_sync(0xffffffff, sum, 2, 4);
  sum += __shfl_down_sync(0xffffffff, sum, 1, 4);
  if (lane == 0 && sum) atomicAdd(partials + blockIdx.x % partial_count, sum);
}

__global__ void sum_partials(TriangleCount* partials) {
  using Sum = cub::BlockReduce<TriangleCount, 256>;
  __shared__ typename Sum::TempStorage storage;
  TriangleCount subtotal = 0;
  for (Count i = threadIdx.x; i < partial_count; i += blockDim.x) subtotal += partials[i];
  const TriangleCount total = Sum(storage).Sum(subtotal);
  if (threadIdx.x == 0) partials[0] = total;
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

__global__ void build_work(const Count* ends, const Count* reversed,
                           const Mask* masks, const GlobalIndex* keys, MaskWork* work, Count size,
                           const Count* lower_ptr, const Vertex* lower_rows, const Vertex* neighbors) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const Vertex col = keys[idx] & ((1u << 27) - 1);
  // A triangle needs i < j < k. The first neighbor of this slice cannot be k.
  const Count begin = (idx == 0 ? 0 : ends[idx - 1]) + 1;
  Count end = reversed[size - 1 - idx];
  // Limit the cost of the upper-bound search to long suffixes.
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
  const unsigned bits = 32 - __builtin_clz(N - 1);
  pack_lower<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, nnz, bits);
  radix_sort(d_cols_rows_zipped, nnz, 0, 2 * bits);
  nnz = unique(d_cols_rows_zipped, nnz);

  // -------- MATRIX L -------- //
  auto [lower_keys, d_mask_l, compressed_size_l] = reduce_by_key(
      thrust::make_transform_iterator(d_cols_rows_zipped, LowerKey{bits}),
      thrust::make_transform_iterator(d_cols_rows_zipped, LaneMask{}), nnz, Or_Custom{});
  // Equal source IDs are already ordered by destination within each
  // group. A stable sort on the source alone gives lexicographic order.
  restore_edges<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, nnz, bits);
  radix_sort(d_cols_rows_zipped, nnz, 32, 32 + bits);
  // create d_row_id_l
  Vertex* d_row_id_l;
  device_alloc(&d_row_id_l, compressed_size_l * sizeof(Vertex));
  // create d_set_ptr_l
  Count* d_set_ptr_l;
  device_alloc(&d_set_ptr_l, (N / 32 + 1) * sizeof(Count));
  cudaMemset(d_set_ptr_l, 0, (N / 32 + 1) * sizeof(Count));
  unpack_lower<<<blocks(compressed_size_l, 256), 256>>>(lower_keys, d_row_id_l, d_set_ptr_l + 1, compressed_size_l);
  inclusive_sum(d_set_ptr_l + 1, d_set_ptr_l + 1, N / 32);

  Count* directory = nullptr;
  if (ordering == Ordering::vertices) {
    Count* offsets;
    device_alloc(&offsets, (compressed_size_l + 1) * sizeof(Count));
    cudaMemset(offsets, 0, (compressed_size_l + 1) * sizeof(Count));
    index_lower<<<blocks(compressed_size_l, 256), 256>>>(lower_keys, d_set_ptr_l, offsets + 1, compressed_size_l, N);
    inclusive_sum(offsets + 1, offsets + 1, compressed_size_l);
    device_alloc(&directory, compressed_size_l * sizeof(Count));
    materialize<<<blocks(compressed_size_l, 256), 256>>>(
        lower_keys, d_set_ptr_l, offsets, d_mask_l, directory, compressed_size_l);
    device_free(offsets);
  }

  device_free(lower_keys);

  // -------- MATRIX U -------- //
  // Singleton rows produce an empty work range, so no separate filtering
  // pass or temporary key and mask arrays are needed.
  Vertex* d_idxs;
  device_alloc(&d_idxs, nnz * sizeof(Vertex));
  extract_neighbors<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, d_idxs, nnz);
  auto [upper_keys, d_mask_u, compressed_size_u] = reduce_by_key(
      thrust::make_transform_iterator(d_cols_rows_zipped, UpperKey{}),
      thrust::make_transform_iterator(d_cols_rows_zipped, LaneMask{}), nnz, Or_Custom{});
  device_free(d_cols_rows_zipped);
  Count *ends, *reversed;
  device_alloc(&ends, compressed_size_u * sizeof(Count));
  device_alloc(&reversed, compressed_size_u * sizeof(Count));
  inclusive_sum(thrust::make_transform_iterator(d_mask_u, Popc_Custom{}), ends, compressed_size_u);
  scan_row_ends({upper_keys, ends, compressed_size_u}, reversed);

  MaskWork* work;
  device_alloc(&work, compressed_size_u * sizeof(MaskWork));
  build_work<<<blocks(compressed_size_u, 256), 256>>>(ends, reversed, d_mask_u,
      upper_keys, work, compressed_size_u, d_set_ptr_l, d_row_id_l, d_idxs);
  device_free(ends);
  device_free(reversed);
  device_free(upper_keys);
  device_free(d_mask_u);
  const unsigned total_num_blocks = blocks(compressed_size_u, warps_per_block * masks_per_warp(directory != nullptr));

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms_preprocessing = 0.0f;
  cudaEventElapsedTime(&ms_preprocessing, start, stop);

  TriangleCount triangle_count = 0, *d_result;
  device_alloc(&d_result, partial_count * sizeof(TriangleCount));
  cudaMemset(d_result, 0, partial_count * sizeof(TriangleCount));

  const dim3 threads(32, warps_per_block);
  const auto kernel = directory ? count_masks<true> : count_masks<false>;
  cudaEventRecord(start);
  kernel<<<total_num_blocks, threads>>>(work, d_mask_l, d_row_id_l, d_set_ptr_l, d_idxs, d_result,
                                       compressed_size_u, directory, N);
  sum_partials<<<1, 256>>>(d_result);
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
