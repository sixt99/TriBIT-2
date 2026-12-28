#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/version.cuh>
#include <cuda/atomic>
#include <cuda/std/tuple>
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
#include <cstring>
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
constexpr unsigned shared_width = 4;

Vertex N;

template <typename T>
void device_alloc(T** devPtr, size_t size) {
  cudaMemPool_t pool;
  cudaDeviceGetDefaultMemPool(&pool, 0);
  cudaError_t status = cudaMallocFromPoolAsync(devPtr, size, pool, 0);
  if (status == cudaErrorMemoryAllocation) {
    // Under memory pressure, asynchronous frees from an earlier
    // phase may be pending. Drain this stream and return unused
    // pool pages before retrying one allocation.
    cudaGetLastError();
    status = cudaStreamSynchronize(0);
    if (status == cudaSuccess) status = cudaMemPoolTrimTo(pool, 0);
    if (status == cudaSuccess) status = cudaMallocFromPoolAsync(devPtr, size, pool, 0);
  }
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

// Exact buckets cover aligned groups of 32 IDs near the diagonal, or
// near the end for degree-sorted vertices. Other IDs share sparse buckets.
struct Bucket {
  Count index;
  bool exact;
};

template <bool degree_ranked>
__device__ Bucket bucket(Vertex k, Vertex j, Count start, Count end, Vertex n) {
  const Count span = end - start;
  const Count sparse = degree_ranked ? span - span / 8 : (span + 3) / 4;
  const Count dense = span - sparse;
  const Vertex base = j << 5;
  const Count group = degree_ranked ? (n - 1 - k) >> 5 : (k - base) >> 5;
  // Use exact buckets everywhere if every remaining group fits.
  if (group < dense || span >= (n >> 5) - j)
    return {degree_ranked ? end - 1 - group : start + group, true};
  // Only reached when the exact groups leave a nonempty range. Scaling
  // the remaining IDs by a power of two preserves sorted order.
  const Vertex range = n - base - (dense << 5);
  const Vertex x = k - base - (degree_ranked ? 0 : dense << 5);
  return {(degree_ranked ? start : start + dense) + __umulhi(x << __clz(range), sparse), false};
}

// Each column owns two words per compressed row. If these cover its
// entire suffix, store masks directly and leave absent rows zeroed.
__device__ bool direct_column(Vertex j, Count span, Vertex n) {
  return 2 * span >= n - (j << 5);
}

template <bool degree_ranked>
__device__ void index_entry(const Mask* mask_l, uint2* directory, Count idx_l, Vertex j,
                            Vertex k, Count start, Count end, Vertex n) {
  if (degree_ranked && direct_column(j, end - start, n)) {
    reinterpret_cast<Mask*>(directory + start)[k - (j << 5)] = mask_l[idx_l];
    return;
  }
  const Count b = bucket<degree_ranked>(k, j, start, end, n).index;
  // Sorted compressed rows often share an index bucket. The last
  // participating lane has the highest index for this bucket.
  if constexpr (degree_ranked) {
    const unsigned peers = __match_any_sync(__activemask(), b);
    const Mask flags = __reduce_or_sync(peers, 1u << (k & 31));
    if ((threadIdx.x & 31) == 31u - __clz(peers)) {
      atomicMax(&directory[b].x, idx_l + 1);
      atomicOr(&directory[b].y, flags);
    }
  } else {
    atomicMax(&directory[b].x, idx_l + 1);
    atomicOr(&directory[b].y, 1u << (k & 31));
  }
}

template <bool degree_ranked>
__global__ void index_lower(const Mask* mask_l, const GlobalIndex* idxs_l, const Count* set_ptr_l,
                            uint2* directory, Count size, Vertex n) {
  const Count idx_l = thread_index();
  if (idx_l >= size) return;
  const GlobalIndex key = idxs_l[idx_l];
  const Vertex j = key >> 32;
  const Vertex k = static_cast<Vertex>(key);
  const Count start = set_ptr_l[j], end = set_ptr_l[j + 1];
  index_entry<degree_ranked>(mask_l, directory, idx_l, j, k, start, end, n);
}

// One warp per column can recover j from the offsets. This lets us reuse
// the 64-bit L keys for the directory on large graphs.
__global__ void index_columns(const Mask* mask_l, const Vertex* rows_l, const Count* set_ptr_l,
                              uint2* directory, Vertex n) {
  const Vertex j = thread_index() / 32;
  if (j >= n / 32) return;
  const Count start = set_ptr_l[j], end = set_ptr_l[j + 1];
  for (Count p = start + threadIdx.x % 32; p < end; p += 32)
    index_entry<true>(mask_l, directory, p, j, rows_l[p], start, end, n);
}

__device__ Mask lookup_lower(Vertex k, Count start, Count end, const Vertex* rows_l, const Mask* mask_l) {
  if (start == end) return 0;
  // Narrow the sorted range, then verify the exact row even for a one-entry bucket.
  Count idx_l = start;
  for (Count span = end - start; span > 1; span = (span + 1) / 2) {
    const Count mid = idx_l + span / 2;
    if (mid < end && rows_l[mid] <= k) idx_l = mid;
  }
  return rows_l[idx_l] == k ? mask_l[idx_l] : 0;
}

struct EdgeChunk {
  std::vector<PackedEdge> edges;
  uint64_t entries = 0;
};

// Each worker owns lines whose first byte lies in [begin, end). File offsets
// advance by line length to avoid a tellg() system call on every entry.
EdgeChunk read_chunk(const std::string& path, std::streamoff begin, std::streamoff end,
                     Vertex rows, size_t reserve) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path);
  file.seekg(begin - 1);
  file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  std::streamoff offset = file.tellg();
  EdgeChunk chunk;
  chunk.edges.reserve(reserve);
  auto parse = [&](const char* pos, const char* last) {
    auto space = [](char c) { return c == ' ' || c == '\t' || c == '\r'; };
    while (pos != last && space(*pos)) ++pos;
    if (pos == last || *pos == '%') return;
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
    if (r == c) return;
    if (r < c) std::swap(r, c);
    chunk.edges.push_back((PackedEdge{c} << 32) | r);
  };

  // Parse complete lines in place. Only a record crossing a buffer or
  // worker boundary needs a separate string, including a final partial line.
  std::vector<char> buffer(1024 * 1024);
  while (offset >= 0 && offset < end) {
    file.read(buffer.data(), std::min<std::streamoff>(end - offset, buffer.size()));
    const char* pos = buffer.data();
    const char* limit = pos + file.gcount();
    if (pos == limit) break;
    while (pos < limit) {
      const auto* nl = static_cast<const char*>(std::memchr(pos, '\n', limit - pos));
      if (!nl) {
        std::string rest;
        std::getline(file, rest);
        rest.insert(0, pos, limit - pos);
        parse(rest.data(), rest.data() + rest.size());
        offset += rest.size() + 1;
        break;
      }
      parse(pos, nl);
      offset += nl - pos + 1;
      pos = nl + 1;
    }
  }
  if (file.bad()) throw std::runtime_error("error reading " + path);
  return chunk;
}

Count read_mtx(const std::string& path, std::vector<EdgeChunk>& chunks, Vertex& input_vertices) {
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
  input_vertices = static_cast<Vertex>(rows);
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
  Count input_edges = 0;  // Non-loop records before peeling or deduplication.
  Vertex input_vertices = 0;  // Matrix dimension before GPU padding.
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

// Pack [column group | row | lane] into 2*bits. The lower reduction
// combines lanes with OR, so their order and multiplicity do not matter.
__global__ void pack_lower(const PackedEdge* input, PackedEdge* edges, Count size, unsigned bits,
                           const Vertex* rank, unsigned shift) {
  const Count idx = thread_index();
  if (idx >= size) return;
  const PackedEdge edge = input[idx];
  Vertex c = edge >> 32, r = static_cast<Vertex>(edge);
  if (rank) {
    const Vertex mask = (1u << shift) - 1;
    const Vertex x = (rank[c >> shift] << shift) | (c & mask);
    const Vertex y = (rank[r >> shift] << shift) | (r & mask);
    c = min(x, y);
    r = max(x, y);
  }
  edges[idx] = (PackedEdge{c & ~31u} << bits) | (PackedEdge{r} << 5) | (c & 31);
}

// The global sort restores [source | destination] before sorting (bits=0
// for its consumers). The segmented sort leaves the lower keys packed.
__device__ PackedEdge unpack_edge(PackedEdge key, unsigned bits) {
  if (!bits) return key;
  const Vertex c = ((key >> bits) & ~31u) | (key & 31);
  const Vertex r = (key >> 5) & ((PackedEdge{1} << bits) - 1);
  return (PackedEdge{c} << 32) | r;
}

__global__ void restore_edges(PackedEdge* edges, Count size, unsigned bits) {
  const Count idx = thread_index();
  if (idx < size) edges[idx] = unpack_edge(edges[idx], bits);
}

__global__ void group_ends(const PackedEdge* edges, Count size, unsigned bits, Count* ends) {
  const Count i = thread_index();
  if (i >= size) return;
  const Vertex group = edges[i] >> (bits + 5);
  if (i + 1 == size || edges[i + 1] >> (bits + 5) != group) ends[group] = i + 1;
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
  unsigned shift = 0;
  __device__ Mask operator()(GlobalIndex key) const { return Mask{1} << (31 - ((key >> shift) & 31)); }
};

struct UpperKey {
  unsigned bits;
  __device__ GlobalIndex operator()(PackedEdge edge) const {
    return unpack_edge(edge, bits) >> 5;
  }
};

__global__ void extract_neighbors(const PackedEdge* edges, Vertex* nnz_idxs, Count* row_ends,
                                 Count size, unsigned bits) {
  const Count k_iter = thread_index();
  if (k_iter >= size) return;
  const PackedEdge edge = unpack_edge(edges[k_iter], bits);
  nnz_idxs[k_iter] = static_cast<Vertex>(edge);
  const Vertex i = edge >> 32;
  if (row_ends && (k_iter + 1 == size || (unpack_edge(edges[k_iter + 1], bits) >> 32) != i))
    row_ends[i] = k_iter + 1;
}

constexpr unsigned sort_threads = 128;
constexpr unsigned keys_per_thread = 8;
constexpr Count group_capacity = sort_threads * keys_per_thread;

// The block sort needs strictly increasing (source, destination) edges and
// bounded groups. A sorted group overflows if two entries group_capacity
// apart share the high 27 source bits. After a general sort, only adjacent
// duplicates matter because packed keys need not be numerically increasing.
template <bool check_groups>
__global__ void detect_violation(const PackedEdge* edges, Count size, Count* flag) {
  for (Count base = blockIdx.x * blockDim.x; base < size - 1; base += gridDim.x * blockDim.x) {
    const Count i = base + threadIdx.x;
    bool bad = false;
    if (i + 1 < size) {
      bad = check_groups ? edges[i] >= edges[i + 1] : edges[i] == edges[i + 1];
      if (check_groups && i + group_capacity < size)
        bad |= (edges[i] >> 37) == (edges[i + group_capacity] >> 37);
    }
    if (__syncthreads_or(bad)) {
      if (threadIdx.x == 0) atomicExch(flag, 1u);
      return;
    }
  }
}

template <bool check_groups>
bool check_edges(const PackedEdge* edges, Count size) {
  Count* flag;
  device_alloc(&flag, sizeof(Count));
  cudaMemset(flag, 0, sizeof(Count));
  detect_violation<check_groups><<<4096, 256>>>(edges, size, flag);
  Count bad;
  const auto status = cudaMemcpy(&bad, flag, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(flag);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  return !bad;
}

// A batched traversal keeps both edge buffers through sorting and
// deduplication. Otherwise return unused buffers to the pool immediately.
struct EdgeScratch {
  PackedEdge* alternate = nullptr;

  PackedEdge* acquire(Count size) const {
    if (alternate) return alternate;
    PackedEdge* output;
    device_alloc(&output, size * sizeof(PackedEdge));
    return output;
  }

  void release(PackedEdge* unused) {
    if (alternate) alternate = unused;
    else device_free(unused);
  }
};

Count unique(PackedEdge*& d_in, Count num_items, EdgeScratch& scratch) {
  if (num_items >= 1000000 && check_edges<false>(d_in, num_items)) return num_items;
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  Count* d_num_selected;
  device_alloc(&d_num_selected, sizeof(Count));
  PackedEdge* d_out = scratch.acquire(num_items);

  cub::DeviceSelect::Unique(d_temp_storage, temp_storage_bytes, d_in, d_out, d_num_selected, num_items);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceSelect::Unique(d_temp_storage, temp_storage_bytes, d_in, d_out, d_num_selected, num_items);
  device_free(d_temp_storage);
  scratch.release(d_in);
  d_in = d_out;

  Count h_count;
  cudaMemcpy(&h_count, d_num_selected, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(d_num_selected);
  return h_count;
}

void radix_sort(PackedEdge*& input, Count size, int first_bit, int end_bit,
                EdgeScratch& scratch) {
  void* temp = nullptr;
  size_t bytes = 0;
  PackedEdge* output = scratch.acquire(size);
  cub::DoubleBuffer<PackedEdge> keys(input, output);
  cub::DeviceRadixSort::SortKeys(temp, bytes, keys, size, first_bit, end_bit);
  device_alloc(&temp, bytes);
  cub::DeviceRadixSort::SortKeys(temp, bytes, keys, size, first_bit, end_bit);
  scratch.release(keys.Alternate());
  device_free(temp);
  input = keys.Current();
}

void fill_empty_groups(Count* ends, Count groups) {
  void* temp = nullptr;
  size_t bytes = 0;
  cub::DeviceScan::InclusiveScan(temp, bytes, ends, ends, cub::Max{}, groups);
  device_alloc(&temp, bytes);
  cub::DeviceScan::InclusiveScan(temp, bytes, ends, ends, cub::Max{}, groups);
  device_free(temp);
}

// A block owns one column group. Omit those shared high bits so each
// sortable key fits in a single register. Restore them on writeback.
__global__ void order_lower(const PackedEdge* edges, PackedEdge* packed, const Count* offsets, unsigned bits) {
  using Sort = cub::BlockRadixSort<unsigned, sort_threads, keys_per_thread>;
  __shared__ typename Sort::TempStorage storage;
  const Count col = blockIdx.x;
  const Count first = offsets[col], size = offsets[col + 1] - first;
  if (!size) return;

  // Padding can tie a real maximum key. It must match all its bits even
  // outside the radix range so either one produces the same packed edge.
  const unsigned pad = (PackedEdge{1} << (bits + 5)) - 1;
  unsigned keys[keys_per_thread];
  #pragma unroll
  for (unsigned j = 0; j < keys_per_thread; ++j) {
    const unsigned i = threadIdx.x + sort_threads * j;
    const PackedEdge edge = i < size ? edges[first + i] : 0;
    keys[j] = i < size ? (static_cast<Vertex>(edge) << 5) | ((edge >> 32) & 31) : pad;
  }
  Sort(storage).SortBlockedToStriped(keys, 0, bits + 5);
  #pragma unroll
  for (unsigned j = 0; j < keys_per_thread; ++j) {
    const unsigned i = threadIdx.x + sort_threads * j;
    if (i < size) packed[first + i] = (PackedEdge{col} << (bits + 5)) | keys[j];
  }
}

Count* group_offsets(const PackedEdge* edges, Count size, unsigned bits, Vertex n) {
  const Count groups = n / 32;
  Count* offsets;
  device_alloc(&offsets, (groups + 1) * sizeof(Count));
  cudaMemset(offsets, 0, (groups + 1) * sizeof(Count));
  group_ends<<<blocks(size, 256), 256>>>(edges, size, bits, offsets + 1);
  fill_empty_groups(offsets + 1, groups);
  return offsets;
}

unsigned sort_upper(PackedEdge*& edges, Count size, unsigned bits, EdgeScratch& scratch, Vertex n) {
  const Count groups = n / 32;
  // For short segments, a global stable radix sort costs less than building
  // offsets. Large segments only need the five within-group source bits.
  if (size / groups < 320 || size < 32768) {
    restore_edges<<<blocks(size, 256), 256>>>(edges, size, bits);
    radix_sort(edges, size, 32, 32 + bits, scratch);
    return 0;
  }
  Count* offsets = group_offsets(edges, size, bits, n);
  PackedEdge* output = scratch.acquire(size);
  void* temp = nullptr;
  size_t bytes = 0;
  // Let CUB alternate between the two edge buffers. The separate input
  // and output overload needs another full buffer on large graphs.
  cub::DoubleBuffer<PackedEdge> keys(edges, output);
  cub::DeviceSegmentedRadixSort::SortKeys(temp, bytes, keys, size, groups, offsets, offsets + 1, 0, 5);
  device_alloc(&temp, bytes);
  cub::DeviceSegmentedRadixSort::SortKeys(temp, bytes, keys, size, groups, offsets, offsets + 1, 0, 5);
  device_free(offsets);
  device_free(temp);
  scratch.release(keys.Alternate());
  edges = keys.Current();
  return bits;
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
                                                                  reductionopt reduction_op,
                                                                  GlobalIndex* d_keys_out = nullptr,
                                                                  Mask* d_values_out = nullptr) {
  Count* d_num_runs_out;
  if (!d_keys_out) device_alloc(&d_keys_out, size * sizeof(GlobalIndex));
  if (!d_values_out) device_alloc(&d_values_out, size * sizeof(Mask));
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

__global__ void unpack_lower(const GlobalIndex* idxs_l, Vertex* rows_l, Count* ends, Count size) {
  const Count idx_l = thread_index();
  if (idx_l >= size) return;
  const GlobalIndex key = idxs_l[idx_l];
  rows_l[idx_l] = static_cast<Vertex>(key);
  // Sorted columns have one writer each. A prefix maximum fills gaps.
  const Vertex j = key >> 32;
  if (idx_l + 1 == size || (idxs_l[idx_l + 1] >> 32) != j) ends[j] = idx_l + 1;
}

// Algorithms 1–2. Each record carries mask_u[j_iter], cols_u[j_iter]
// and a trimmed interval of k_iter values in nnz_idxs for row i.
// Grouping may permute these records after their row bounds are resolved.
struct alignas(16) MaskWork {
  Mask slice_u;
  Vertex j;
  Count k_begin, k_end;
};

template <bool degree_ranked>
__device__ __forceinline__ Mask indexed_lower(Vertex k, Vertex j, Count start, Count end,
                                               const Vertex* rows_l, const Mask* mask_l,
                                               const uint2* directory, Vertex n) {
  Mask slice_l = 0;
  if (degree_ranked && direct_column(j, end - start, n)) {
    slice_l = reinterpret_cast<const Mask*>(directory + start)[k - (j << 5)];
  } else {
    const Bucket b = bucket<degree_ranked>(k, j, start, end, n);
    const uint2 hit = directory[b.index];
    const Mask bit = 1u << (k & 31);
    if (hit.y & bit) {
      if (b.exact) {
        // Count present rows from this bit through bit 31, inclusive.
        slice_l = mask_l[hit.x - __popc(hit.y & (0u - bit))];
      } else {
        // Sparse bits can alias. Check the row and bound the linear walk.
        Count idx_l = hit.x - 1;
        while (idx_l > start && rows_l[idx_l] > k) {
          if (hit.x - idx_l == 16) {
            slice_l = lookup_lower(k, start, idx_l, rows_l, mask_l);
            break;
          }
          --idx_l;
        }
        if (rows_l[idx_l] == k) slice_l = mask_l[idx_l];
      }
    }
  }
  return slice_l;
}

// Each run holds c_{q,v} for up to sixteen consecutive vertex IDs v in
// one slice j. Keep the compressed positions, including any holes in v.
struct TileStart {
  const GlobalIndex* idxs_l;
  __device__ bool operator()(Count p) const {
    return !p || (idxs_l[p] >> 4) != (idxs_l[p - 1] >> 4);
  }
};

template <class Predicate>
Count select_tiles(Predicate keep, Count size, Count*& tiles) {
  Count* count;
  device_alloc(&tiles, size * sizeof(Count));
  device_alloc(&count, sizeof(Count));
  void* temp = nullptr;
  size_t bytes = 0;
  auto input = thrust::make_counting_iterator(0u);
  cub::DeviceSelect::If(temp, bytes, input, tiles, count, size, keep);
  device_alloc(&temp, bytes);
  cub::DeviceSelect::If(temp, bytes, input, tiles, count, size, keep);
  device_free(temp);
  Count result;
  cudaMemcpy(&result, count, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(count);
  return result;
}

// For i < v < k, intersect c_{q,v} and c_{q,k} over i in slice q.
// Output (v,k) counts only when the bit for v in c_{j,k} confirms v -> k.
// The strict orientation in L then assigns each triangle to exactly one tile.
__global__ void count_tiles(const Count* tiles, Count size, const GlobalIndex* idxs_l,
                            const Mask* mask_l, const Vertex* rows_l, const Count* set_ptr_l,
                            const uint2* directory, Vertex n, TriangleCount* tc_partials) {
  const Count tile = blockIdx.x * blockDim.y + threadIdx.y;
  if (tile >= size) return;
  const unsigned t = threadIdx.x;
  const Count first = tiles[tile];
  const GlobalIndex key = idxs_l[first];
  const Vertex q = key >> 32, j = Vertex(key) >> 5;
  const Count end_q = set_ptr_l[q + 1], start = set_ptr_l[j], end = set_ptr_l[j + 1];
  if (start == end || first + 1 >= end_q) return;
  // Lane quartet r holds rows r and r+8. Use the actual IDs for
  // membership tests because missing vertices have no entry in L.
  const Count p = first + t / 4;
  const Vertex v = p < end_q ? rows_l[p] : UINT32_MAX;
  const Vertex v2 = p + 8 < end_q ? rows_l[p + 8] : UINT32_MAX;
  const Vertex group = Vertex(key) >> 4;
  const Mask bit = 1u << (31 - (v & 31));
  const Mask bit2 = 1u << (31 - (v2 & 31));
  // One 32-bit slice per dot product. Pad the other three words with zeros.
  const Mask matA = (v >> 4) == group && !(t & 3) ? mask_l[p] : 0;
  const Mask matA2 = (v2 >> 4) == group && !(t & 3) ? mask_l[p + 8] : 0;
  const Mask relevant = __reduce_or_sync(0xffffffff, (matA ? bit : 0) | (matA2 ? bit2 : 0));
  // k must occur in both columns. Probe the longer one using the index.
  // In q, k must follow the first v. The gate enforces v < k in either direction.
  const bool scan_j = end - start < end_q - first - 1;
  const Count begin = scan_j ? start : first + 1;
  const Count limit = scan_j ? end : end_q;
  const Count lo = scan_j ? set_ptr_l[q] : start;
  const Count hi = scan_j ? end_q : end;
  const Vertex lookup_j = scan_j ? q : j;
  TriangleCount result = 0;
  for (Count base = begin; base < limit; base += 32) {
    const Count pos = base + t;
    Mask gate = 0, col = 0;
    if (pos < limit) {
      const Vertex k = rows_l[pos];
      const Mask hit = indexed_lower<false>(k, lookup_j, lo, hi, rows_l, mask_l, directory, n);
      gate = scan_j ? mask_l[pos] : hit;
      col = scan_j ? hit : mask_l[pos];
      gate = col ? gate & relevant : 0;
    }
    const unsigned valid = __ballot_sync(0xffffffff, gate != 0);
    #pragma unroll
    for (unsigned offset = 0; offset < 32; offset += 8) {
      if (!(valid & (255u << offset))) continue;
      const Mask b = __shfl_sync(0xffffffff, col, offset + t / 4);
      const Mask matB = (t & 3) ? 0 : b;
      const unsigned lane = offset + 2 * (t & 3);
      const Mask gate0 = __shfl_sync(0xffffffff, gate, lane);
      const Mask gate1 = __shfl_sync(0xffffffff, gate, lane + 1);
      unsigned matC0, matC1, matC2, matC3;
      asm("mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc "
          "{%0, %1, %2, %3}, {%4, %5}, {%6}, {0, 0, 0, 0};"
          : "=r"(matC0), "=r"(matC1), "=r"(matC2), "=r"(matC3) : "r"(matA), "r"(matA2), "r"(matB));
      result += ((gate0 & bit) ? matC0 : 0) + ((gate1 & bit) ? matC1 : 0) +
                ((gate0 & bit2) ? matC2 : 0) + ((gate1 & bit2) ? matC3 : 0);
    }
  }
  for (int delta = 16; delta; delta /= 2)
    result += __shfl_down_sync(0xffffffff, result, delta);
  if (!t && result) atomicAdd(tc_partials + blockIdx.x % partial_count, result);
}

// A warp uses four 32-bit words for each 128-bit Tensor Core operand.
// Each quartet repeats the same four masks or the same single mask.
template <bool degree_ranked, bool indexed = true, unsigned width = degree_ranked ? 1 : shared_width>
__global__ void count_masks(const MaskWork* work, const Mask* mask_l, const Vertex* rows_l,
                            const Count* set_ptr_l, const Vertex* nnz_idxs, TriangleCount* tc_partials,
                            Count size, const uint2* directory, Vertex n) {
  static_assert(width == 1 || width == 4);
  const unsigned t = threadIdx.x;
  const unsigned w = threadIdx.y;
  const Count global_warp_id = blockIdx.x * blockDim.y + w;
  const Count work_idx = global_warp_id * width + t % width;
  const MaskWork task = work_idx < size ? work[work_idx] : MaskWork{};
  const Vertex j = task.j;
  const Count start = set_ptr_l[j], end = set_ptr_l[j + 1];
  TriangleCount result = 0;
  // All lanes execute each MMA, including zero-padded lanes on the last tile.
  for (Count k_iter = task.k_begin + t / width; __any_sync(0xffffffff, k_iter < task.k_end); k_iter += 32 / width) {
    Mask slice_l = 0;
    if (k_iter < task.k_end && start < end) {
      const Vertex k = nnz_idxs[k_iter];
      if constexpr (!indexed) {
        slice_l = lookup_lower(k, start, end, rows_l, mask_l);
      } else {
        slice_l = indexed_lower<degree_ranked>(k, j, start, end, rows_l, mask_l, directory, n);
      }
    }
    // Every matA row repeats the same four masks. Each matB column holds four
    // matching lower masks. Lanes 0..3 own the eight results of row zero.
    unsigned matC0, matC1;
    asm("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1}, {%2}, {%3}, {0, 0};"
        : "=r"(matC0), "=r"(matC1) : "r"(task.slice_u), "r"(slice_l));
    result += matC0 + matC1;
  }
  result += __shfl_down_sync(0xffffffff, result, 2, 4);
  result += __shfl_down_sync(0xffffffff, result, 1, 4);
  if (t == 0 && result) atomicAdd(tc_partials + blockIdx.x % partial_count, result);
}

__global__ void sum_partials(TriangleCount* tc_partials) {
  using Sum = cub::BlockReduce<TriangleCount, 256>;
  __shared__ typename Sum::TempStorage storage;
  TriangleCount subtotal = 0;
  for (Count i = threadIdx.x; i < partial_count; i += blockDim.x) subtotal += tc_partials[i];
  const TriangleCount tc = Sum(storage).Sum(subtotal);
  if (threadIdx.x == 0) tc_partials[0] = tc;
}

// Residual degree-ranked work is mostly short, uneven lists. Assign four
// lanes per task so they can stop independently. Neighboring tasks reuse
// the same column after group_work. Hoist the column format out of the scan.
constexpr unsigned residual_width = 8;
__global__ void count_residual(const MaskWork* work, const Mask* mask_l, const Vertex* rows_l,
                               const Count* set_ptr_l, const Vertex* nnz_idxs, TriangleCount* tc_partials,
                               Count size, const uint2* directory, Vertex n) {
  const unsigned t = threadIdx.x;
  const Count warp = blockIdx.x * blockDim.y + threadIdx.y;
  const Count p = warp * residual_width + t % residual_width;
  const MaskWork task = p < size ? work[p] : MaskWork{};
  const Vertex j = task.j;
  const Count start = set_ptr_l[j], end = set_ptr_l[j + 1], span = end - start;
  const Count first = task.k_begin + t / residual_width;
  constexpr unsigned step = 32 / residual_width;
  TriangleCount result = 0;
  if (start < end) {
    if (direct_column(j, span, n)) {
      const auto* masks = reinterpret_cast<const Mask*>(directory + start);
      #pragma unroll 4
      for (Count pos = first; pos < task.k_end; pos += step)
        result += __popc(masks[nnz_idxs[pos] - (j << 5)] & task.slice_u);
    } else if (span >= (n >> 5) - j) {
      // Exact 32-bit bitmap for every group through the end of the graph.
      for (Count pos = first; pos < task.k_end; pos += step) {
        const Vertex k = nnz_idxs[pos];
        const uint2 hit = directory[end - 1 - ((n - 1 - k) >> 5)];
        const Mask bit = 1u << (k & 31);
        if (hit.y & bit)
          result += __popc(mask_l[hit.x - __popc(hit.y & (0u - bit))] & task.slice_u);
      }
    } else {
      for (Count pos = first; pos < task.k_end; pos += step) {
        const Vertex k = nnz_idxs[pos];
        result += __popc(indexed_lower<true>(k, j, start, end, rows_l, mask_l, directory, n) & task.slice_u);
      }
    }
  }
  for (int delta = 16; delta; delta /= 2)
    result += __shfl_down_sync(0xffffffff, result, delta);
  if (!t && result) atomicAdd(tc_partials + blockIdx.x % partial_count, result);
}

// Read compressed keys backwards. Mark the last slice of each row with its
// exclusive neighbor offset. A prefix minimum propagates it to earlier slices.
struct RowBoundary {
  const GlobalIndex* idxs_u;
  const Count* nnz_long;
  Count size;

  __device__ Count operator()(Count reverse_idx) const {
    const Count j_iter = size - 1 - reverse_idx;
    return j_iter + 1 == size || (idxs_u[j_iter] >> 27) != (idxs_u[j_iter + 1] >> 27) ? nnz_long[j_iter] : UINT32_MAX;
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

__global__ void build_work(const Count* nnz_long, const Count* row_ends, bool dense,
                           const Mask* mask_u, const GlobalIndex* idxs_u, MaskWork* work, Count size,
                           const Count* set_ptr_l, const Vertex* rows_l, const Vertex* nnz_idxs) {
  const Count j_iter = thread_index();
  if (j_iter >= size) return;
  const Vertex j = idxs_u[j_iter] & ((1u << 27) - 1);
  // j is a slice index. Its first neighbor cannot close a triangle as k.
  const Count k_begin = (j_iter == 0 ? 0 : nnz_long[j_iter - 1]) + 1;
  // The high bits give row i. row_ends stores nnz_ptr_u[i + 1] by row or in reverse slice order.
  Count k_end = row_ends[dense ? idxs_u[j_iter] >> 27 : size - 1 - j_iter];
  // Limit the cost of the upper-bound search to long suffixes.
  if (k_end - k_begin > 32) {
    const Count start = set_ptr_l[j], end = set_ptr_l[j + 1];
    if (start == end) {
      k_end = k_begin;
    } else {
      const Vertex limit = rows_l[end - 1];
      if (nnz_idxs[k_end - 1] > limit) {
        Count lo = k_begin, hi = k_end;
        while (lo < hi) {
          const Count mid = lo + (hi - lo) / 2;
          if (nnz_idxs[mid] <= limit) lo = mid + 1;
          else hi = mid;
        }
        k_end = lo;
      }
    }
  }
  work[j_iter] = {mask_u[j_iter], j, k_begin, k_end};
}

// A dense suffix of U for degree-ranked graphs. Rows farther from the
// highest IDs have fewer neighbors there, so they cover narrower suffixes.
// Every boundary is a multiple of 32. For i < v < k, hot(i,v) implies
// hot(i,k) and hot(v,k). This lets the edge (i,v) alone choose which
// kernel owns the triangle, without splitting any U mask across kernels.
struct HubRegion {
  Vertex n;
  Count band, width;

  __host__ __device__ bool hot(Vertex i, Vertex v) const {
    const Count distance = n - i;
    if (distance > 4 * band) return false;
    const unsigned shift = (distance > band) + (distance > 2 * band);
    return n - v <= (width >> shift);
  }
};

struct HubMasks {
  HubRegion region{};
  Mask* mat = nullptr;

  // Consecutive rows within each 256-bit K block. The tail may begin
  // inside a global 256-vertex group, so all block numbers are relative.
  __device__ Mask* row(Vertex i, Count block) const {
    // Block heights are B for the first half, 2B for the next
    // quarter and 4B for the final quarter. Index from the block end.
    const Count w = region.width / 256, end = block + 1;
    const Count bands = end > 3 * w / 4 ? 4 * end - 2 * w :
                        end > w / 2 ? 2 * end - w / 2 : end;
    return mat + (bands * region.band - (region.n - i)) * 8;
  }
};

constexpr unsigned hub_samples = 1u << 17;
constexpr unsigned hub_shapes = 8;

__host__ __device__ HubRegion hub_region(Vertex n, unsigned shape) {
  constexpr unsigned bands[] = {8, 12, 16, 24, 32, 48, 64, 96};
  constexpr unsigned widths[] = {6, 8, 12, 16, 24, 32, 48, 64};
  return {n, bands[shape] * 1024, widths[shape] * 1024};
}

// Sample runs in sorted U. A run head would scan the rest of its row.
// Shapes are nested, so a prefix sum gives the work saved by each choice.
__global__ void sample_hubs(const PackedEdge* edges, Count size, unsigned bits, Vertex n,
                            const Count* row_ends, TriangleCount* costs) {
  const Count p = uint64_t(thread_index()) * size / hub_samples;
  const PackedEdge edge = unpack_edge(edges[p], bits);
  const Vertex i = edge >> 32, v = Vertex(edge);
  if (!hub_region(n, hub_shapes - 1).hot(i, v)) return;
  if (p && (unpack_edge(edges[p - 1], bits) >> 5) == (edge >> 5)) return;
  #pragma unroll
  for (unsigned h = 0; h < hub_shapes; ++h) {
    if (hub_region(n, h).hot(i, v)) {
      atomicAdd(costs + h, TriangleCount(row_ends[i] - p - 1));
      return;
    }
  }
}

HubMasks choose_hubs(const PackedEdge* edges, Count size, unsigned bits, const Count* row_ends, Vertex n) {
  HubMasks hubs;
  if (n < 32768 || size < hub_samples) return hubs;
  TriangleCount host[hub_shapes], *costs;
  device_alloc(&costs, sizeof(host));
  cudaMemset(costs, 0, sizeof(host));
  sample_hubs<<<hub_samples / 256, 256>>>(edges, size, bits, n, row_ends, costs);
  const auto status = cudaMemcpy(host, costs, sizeof(host), cudaMemcpyDeviceToHost);
  device_free(costs);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));

  // H100 scheduling heuristic. Dense work grows with band * width^2.
  // Require a margin for launching the extra kernel and filling U.
  double best = 150e6;
  TriangleCount saved = 0;
  for (unsigned h = 0; h < hub_shapes; ++h) {
    const HubRegion r = hub_region(n, h);
    // Reserve larger suffixes for billion-edge inputs.
    if (r.band > 32768 && size < 1000000000) break;
    // Limit packed storage to four bytes per unique edge.
    const size_t bytes = size_t(2 * r.band) * r.width / 8;
    if (4 * r.band > n || bytes > size_t(size) * 4) break;
    saved += host[h];
    const double score = double(saved) * size / hub_samples -
                         1e5 * (r.band / 1024) * (r.width / 1024) * (r.width / 1024);
    if (score > best) {
      best = score;
      hubs.region = r;
    }
  }
  if (hubs.region.band) {
    const size_t bytes = size_t(2 * hubs.region.band) * hubs.region.width / 8;
    device_alloc(&hubs.mat, bytes);
    cudaMemset(hubs.mat, 0, bytes);
  }
  return hubs;
}

__global__ void fill_hubs(const PackedEdge* edges, Count size, unsigned bits, HubMasks hubs) {
  const Count p = thread_index();
  if (p >= size) return;
  const PackedEdge edge = unpack_edge(edges[p], bits);
  const Vertex i = edge >> 32, v = Vertex(edge);
  if (!hubs.region.hot(i, v)) return;
  const unsigned peers = __match_any_sync(__activemask(), edge >> 5);
  const Mask mask = __reduce_or_sync(peers, 1u << (v & 31));
  if (p % 32 == unsigned(__ffs(peers) - 1)) {
    const Vertex col = v - (hubs.region.n - hubs.region.width);
    atomicOr(hubs.row(i, col / 256) + (col / 32) % 8, mask);
  }
}

// Eight MMA instructions per K block produce one 32 x 32 tile of U * U^T. Reuse A and B
// across both halves of the output and accumulate over k in registers.
// U(v,k) enforces k > v. Apply the 32 closing-edge masks only once.
__global__ void count_hubs(HubMasks hubs, TriangleCount* partials) {
  const unsigned t = threadIdx.x, row = t / 4, word = t % 4;
  const HubRegion r = hubs.region;
  const Vertex v = r.n - r.width + blockIdx.x * 32;
  const Vertex i = r.n - 4 * r.band + (blockIdx.y * blockDim.y + threadIdx.y) * 32;
  if (i > v || !r.hot(i, v)) return;
  const Count first = blockIdx.x / 8;
  const Mask gate = hubs.row(i + t, first)[blockIdx.x % 8];
  if (!__any_sync(0xffffffff, gate)) return;
  unsigned acc[2][4][4] = {};
  #pragma unroll 1
  for (Count k = first; k < r.width / 256; ++k) {
    // Pair adjacent words per lane. Both operands use the same permutation
    // of K, which preserves the intersection population count.
    #pragma unroll
    for (unsigned a = 0; a < 2; ++a) {
      const auto a0 = reinterpret_cast<const uint2*>(hubs.row(i + 16 * a + row, k))[word];
      const auto a1 = reinterpret_cast<const uint2*>(hubs.row(i + 16 * a + row + 8, k))[word];
      #pragma unroll
      for (unsigned b = 0; b < 4; ++b) {
        const auto col = reinterpret_cast<const uint2*>(hubs.row(v + 8 * b + row, k))[word];
        auto& c = acc[a][b];
        asm("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a0.x), "r"(a1.x), "r"(a0.y), "r"(a1.y), "r"(col.x), "r"(col.y));
      }
    }
  }
  // At most 32 * 32 * 65536 contributions per warp.
  unsigned subtotal = 0;
  #pragma unroll
  for (unsigned a = 0; a < 2; ++a) {
    Mask g0 = __shfl_sync(0xffffffff, gate, row + 16 * a) >> (word * 2);
    Mask g1 = __shfl_sync(0xffffffff, gate, row + 16 * a + 8) >> (word * 2);
    #pragma unroll
    for (unsigned b = 0; b < 4; ++b) {
      const auto& c = acc[a][b];
      subtotal += ((g0 & 1) ? c[0] : 0) + ((g0 & 2) ? c[1] : 0) +
                  ((g1 & 1) ? c[2] : 0) + ((g1 & 2) ? c[3] : 0);
      g0 >>= 8;
      g1 >>= 8;
    }
  }
  subtotal = __reduce_add_sync(0xffffffff, subtotal);
  if (!t && subtotal)
    atomicAdd(partials + (blockIdx.x + blockIdx.y * gridDim.x) % partial_count, subtotal);
}

// Sorted, unique upper edges imply runs of at most 32 neighbors. Emit
// one task per run directly from its first edge. Skip trailing singletons
// and runs already assigned to count_hubs.
struct UpperWork {
  const PackedEdge* edges;
  const Count* row_ends;
  const Vertex* nnz_idxs;
  HubRegion region;
  unsigned bits;

  __device__ MaskWork operator()(Count p) const {
    const PackedEdge edge = unpack_edge(edges[p], bits);
    const Vertex i = edge >> 32, v = Vertex(edge), j = v >> 5;
    if (region.band && region.hot(i, v)) return {};
    if (p && (unpack_edge(edges[p - 1], bits) >> 5) == (edge >> 5)) return {};
    const Count end = row_ends[i];
    if (p + 1 == end) return {};
    Mask mask = 1u << (31 - (v & 31));
    for (Count k = p + 1; k < end && (nnz_idxs[k] >> 5) == j; ++k)
      mask |= 1u << (31 - (nnz_idxs[k] & 31));
    return {mask, j, p + 1, end};
  }
};

struct NonemptyWork {
  __device__ bool operator()(const MaskWork& task) const { return task.slice_u != 0; }
};

Count select_work(UpperWork upper, Count size, MaskWork*& work, Count offset = 0) {
  Count* count;
  device_alloc(&count, sizeof(Count));
  device_alloc(&work, size * sizeof(MaskWork));
  auto input = thrust::make_transform_iterator(thrust::make_counting_iterator(offset), upper);
  size_t bytes = 0;
  void* temp = nullptr;
  cub::DeviceSelect::If(temp, bytes, input, work, count, size, NonemptyWork{});
  device_alloc(&temp, bytes);
  cub::DeviceSelect::If(temp, bytes, input, work, count, size, NonemptyWork{});
  Count result;
  const auto status = cudaMemcpy(&result, count, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(count);
  device_free(temp);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  return result;
}

struct WorkColumn {
  __host__ __device__ auto operator()(MaskWork& task) const {
    return cuda::std::tie(task.j);
  }
};

void group_work(MaskWork*& work, Count size, unsigned column_bits) {
  MaskWork* result;
  device_alloc(&result, size * sizeof(MaskWork));
  cub::DoubleBuffer<MaskWork> keys(work, result);
  void* temp = nullptr;
  size_t bytes = 0;
  cub::DeviceRadixSort::SortKeys(temp, bytes, keys, size, WorkColumn{}, 0, column_bits);
  device_alloc(&temp, bytes);
  cub::DeviceRadixSort::SortKeys(temp, bytes, keys, size, WorkColumn{}, 0, column_bits);
  device_free(temp);
  device_free(keys.Alternate());
  work = keys.Current();
}

void print_summary(const Config& config, uint64_t total_num_blocks, float ms_preprocessing, float ms,
                   TriangleCount tc) {
  const double total_ms = static_cast<double>(ms_preprocessing) + ms;
  const double triangles_per_sec = ms > 0.0f ? tc * 1000.0 / ms : 0.0;
  const double input_gedges_per_sec = total_ms > 0.0 ? config.input_edges / (total_ms * 1e6) : 0.0;
  printf(
      "============================================================\n"
      "                 Triangle Counting Summary\n"
      "============================================================\n"
      "Graph              : %s\n"
      "Edges              : %" PRIu32 "\n"
      "Vertices           : %" PRIu32 "\n"
      "Blocks of threads  : %" PRIu64 "\n"
      "Preprocessing (ms) : %.3f\n"
      "Kernel (ms)        : %.3f\n"
      "Total GPU (ms)     : %.3f\n"
      "Triangles          : %llu\n"
      "Triangles/sec      : %.2f\n"
      "Input GEdges/sec   : %.3f\n"
      "============================================================\n",
      config.input_file.c_str(), config.input_edges, config.input_vertices, total_num_blocks,
      ms_preprocessing, ms, total_ms, tc, triangles_per_sec, input_gedges_per_sec);
}

enum class Ordering { original, slices, vertices };

struct Traversal {
  Ordering order;
  unsigned words;  // Four or eight for dense strips.
  bool peel = false;  // Remove degree-one endpoints before ranking.
  Count sparse_capacity = 0;  // Try sparse strips before compressed masks.
  bool sample_rank = false;
};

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
__global__ void choose_order(const Count* histogram, Count bins, Count samples, Vertex n,
                             bool resident, bool allow_strips, Count size, Traversal* result) {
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
    const Count local = histogram[bins + 1];
    // Very skewed, near-tree inputs can have many adjacent entries
    // but few closed wedges. Do not build a strip table for those hubs.
    if (size >= 32768 && size <= uint64_t(n) * 2 && skew >= 64) {
      *result = {Ordering::vertices, 0, true, 0};
      return;
    }
    // Prefer narrower strips for highly clustered input. Wider strips
    // amortize closure checks on dense graphs with longer candidate lists.
    if (allow_strips && (skew >= 1.05 || local > samples / 2)) {
      const bool clustered = local * 6 > samples * 5;
      const bool rank = !clustered && skew >= 1.05 && skew < 2;
      *result = {rank ? Ordering::vertices : Ordering::original, clustered ? 4u : 8u};
      return;
    }
    result->peel = false;
    result->words = 0;
    // High adjacent bitmap reuse predicts many edges per 128 x 16 tile.
    // Leave more hash slots for the less clustered end of this range.
    const bool sparse = size >= 32768 && local * 100 >= samples * 78;
    // A dense, highly local input needs fewer hash slots per edge.
    // Keep headroom on sparser inputs where a failed build is costly.
    const bool clustered = local * 100 >= samples * 84;
    const Count per_slot = !clustered ? 24 : (resident && size >= 16ull * n ? 38 : 28);
    result->sparse_capacity = sparse ? size / per_slot : 0;
    if (skew < 1.05 || (histogram[bins + 1] > samples / 2 && histogram[bins] < samples / 8))
      result->order = Ordering::original;
    else if (n >= 16384 && histogram[bins] * 8 >= samples)
      result->order = Ordering::slices;
    else
      result->order = Ordering::vertices;

    // Slice degrees pool 32 IDs. A smaller sample there still covers
    // many incident edges. Retain all records for highly local runs.
    const bool slices = result->order == Ordering::slices;
    if (resident) {
      result->sample_rank = size >= 8000000 &&
                            (slices ? size >= 4ull * n && local < samples * 3 / 4
                                    : size >= 32ull * n && local < samples / 8);
    } else {
      // Batched graphs use vertex ranks regardless of the initial order.
      // Avoid sampling the densest inputs or strongly clustered rows.
      result->sample_rank = size >= 8ull * n && size < 256ull * n && local < samples / 8;
    }
  }
}

Traversal select_traversal(const PackedEdge* edges, Count size, bool resident) {
  if (N > size || size < 4096) return {Ordering::original, 0};
  const Count samples = std::min(size, sample_limit);
  const Count bins = std::min(N, max_bins);
  Count* histogram;
  // Budget 18 bytes per input entry for the triangular array plus its
  // diagonal padding, within the resident budget. Bound word offsets and the
  // per-warp 32-bit subtotal even for complete graphs.
  const uint64_t padded = (uint64_t(N) + 255) / 256 * 256;
  const bool allow_strips = resident && padded <= 262144 && padded * padded <= 288ull * size;
  Traversal* result;
  device_alloc(&histogram, (bins + 2) * sizeof(Count));
  device_alloc(&result, sizeof(Traversal));
  cudaMemset(histogram, 0, (bins + 2) * sizeof(Count));
  sample_endpoints<<<blocks(samples, 256), 256>>>(edges, size, N, bins, samples, histogram);
  choose_order<<<1, 256>>>(histogram, bins, samples, N, resident, allow_strips, size, result);
  Traversal traversal;
  const auto status = cudaMemcpy(&traversal, result, sizeof(traversal), cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  device_free(result);
  device_free(histogram);
  return traversal;
}

__device__ void add_degree(Count* degree, Vertex v) {
  const unsigned peers = __match_any_sync(__activemask(), v);
  if (threadIdx.x % 32 == __ffs(peers) - 1) atomicAdd(degree + v, __popc(peers));
}

__global__ void degrees(const PackedEdge* edges, Count size, Count* degree, unsigned shift, Count stride) {
  // Take four consecutive edges per 32 for sampled vertex ranks.
  // Slice and strip ranks use one edge per 16 and 128 respectively.
  const Count t = thread_index();
  const Count i = !shift && stride > 1 ? (t / 4) * (4 * stride) + t % 4 : t * stride;
  if (i >= size) return;
  const PackedEdge edge = edges[i];
  add_degree(degree, (edge >> 32) >> shift);
  add_degree(degree, static_cast<Vertex>(edge) >> shift);
}

// Track whether each vertex occurred once or at least twice. Each warp
// contributes one update per distinct endpoint. Once a bit in alive is
// set, subsequent occurrences cannot change the decision.
__device__ void mark_endpoint(Mask* seen, Mask* alive, Vertex v) {
  const unsigned peers = __match_any_sync(__activemask(), v);
  if (threadIdx.x % 32 != __ffs(peers) - 1) return;
  const Count word = v >> 5;
  const Mask bit = 1u << (v & 31);
  cuda::atomic_ref<Mask, cuda::thread_scope_device> entry(alive[word]);
  if (entry.load(cuda::memory_order_relaxed) & bit) return;
  if (__popc(peers) > 1 || (atomicOr(seen + word, bit) & bit))
    entry.fetch_or(bit, cuda::memory_order_relaxed);
}

__global__ void mark_endpoints(const PackedEdge* edges, Count size, Mask* seen, Mask* alive) {
  const Count i = thread_index();
  if (i >= size) return;
  const PackedEdge edge = edges[i];
  mark_endpoint(seen, alive, edge >> 32);
  mark_endpoint(seen, alive, Vertex(edge));
}

// A triangle requires two incident records per endpoint. Duplicates
// can only keep extra vertices. The later OR and unique remove them.
struct KeepEdge {
  const Mask* alive;

  __device__ bool test(Vertex v) const {
    return (alive[v >> 5] >> (v & 31)) & 1;
  }
  __device__ bool operator()(PackedEdge edge) const {
    return test(edge >> 32) && test(Vertex(edge));
  }
};

// The prefix counts surviving IDs in earlier words. A population count
// finishes the rank inside this word, preserving the original ID order.
__global__ void compact_ids(PackedEdge* edges, Count size, const Mask* alive, const Count* offsets) {
  const Count i = thread_index();
  if (i >= size) return;
  const PackedEdge edge = edges[i];
  auto rank = [&](Vertex v) {
    return offsets[v >> 5] + __popc(alive[v >> 5] & ((1u << (v & 31)) - 1));
  };
  edges[i] = (PackedEdge{rank(edge >> 32)} << 32) | rank(Vertex(edge));
}

Count peel_edges(const PackedEdge* input, PackedEdge* output, Count size, Vertex& n) {
  const Count words = n / 32;
  Mask *seen, *alive;
  device_alloc(&seen, words * sizeof(Mask));
  device_alloc(&alive, words * sizeof(Mask));
  cudaMemset(seen, 0, words * sizeof(Mask));
  cudaMemset(alive, 0, words * sizeof(Mask));
  mark_endpoints<<<blocks(size, 256), 256>>>(input, size, seen, alive);
  device_free(seen);

  // Store the edge count after the prefix sentinel for one host copy.
  Count* offsets;
  device_alloc(&offsets, (words + 2) * sizeof(Count));
  Count* count = offsets + words + 1;
  size_t bytes = 0;
  void* temp = nullptr;
  cub::DeviceSelect::If(temp, bytes, input, output, count, size, KeepEdge{alive});
  device_alloc(&temp, bytes);
  cub::DeviceSelect::If(temp, bytes, input, output, count, size, KeepEdge{alive});
  device_free(temp);
  cudaMemset(offsets, 0, sizeof(Count));
  inclusive_sum(thrust::make_transform_iterator(alive, Popc_Custom{}), offsets + 1, words);
  Count sizes[2];
  const auto status = cudaMemcpy(sizes, offsets + words, sizeof(sizes), cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  const Count remaining = sizes[1];
  n = (sizes[0] + 31) / 32 * 32;
  if (remaining)
    compact_ids<<<blocks(remaining, 256), 256>>>(output, remaining, alive, offsets);
  device_free(alive);
  device_free(offsets);
  return remaining;
}

// Keep wider bins for whole slices to preserve locality. Six radix
// bits suffice for the usual vertex ordering. Use a seventh bit to
// distinguish four subranges per power of two in sampled ranks.
template <bool compact>
__global__ void bucket_degree(const Count* degree, Vertex* ids, Count* keys, Count n, unsigned shift,
                              bool sampled = false) {
  const Count i = thread_index();
  if (i >= n) return;
  if constexpr (!compact) ids[i] = i;
  const Count d = degree[ids[i]], bits = 32 - __clz(d);
  if (sampled)
    keys[i] = bits <= 2 ? d : 4 * (bits - 2) + ((d >> (bits - 3)) & 3);
  else
    keys[i] = (shift || bits < 2) ? bits : 2 * bits - 2 + ((d >> (bits - 2)) & 1);
}

struct NonzeroDegree {
  const Count* degree;
  __device__ bool operator()(Vertex i) const { return degree[i] != 0; }
};

// Leaf removal can leave the vast majority of vertices isolated.
// Sort only IDs referenced by an edge. Their ranks still end at n - 1.
Count active_vertices(const Count* degree, Vertex* ids, Count groups) {
  Count* count;
  device_alloc(&count, sizeof(Count));
  auto input = thrust::make_counting_iterator(0u);
  size_t bytes = 0;
  void* temp = nullptr;
  cub::DeviceSelect::If(temp, bytes, input, ids, count, groups, NonzeroDegree{degree});
  device_alloc(&temp, bytes);
  cub::DeviceSelect::If(temp, bytes, input, ids, count, groups, NonzeroDegree{degree});
  Count result;
  const auto status = cudaMemcpy(&result, count, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(temp);
  device_free(count);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  return result;
}

__global__ void invert(const Vertex* ids, Vertex* rank, Count n, Count offset) {
  const Count i = thread_index();
  if (i < n) rank[ids[i]] = i + offset;
}

// Rank by degree buckets, preserving the order inside each group. A
// stride above one samples only for ranking. Every edge is still counted.
Vertex* rank_groups(const PackedEdge* input, Count size, unsigned shift, Count stride, Vertex n) {
  const Count groups = ((n - 1) >> shift) + 1;
  Count *degree, *sorted;
  Vertex *ids, *order;
  device_alloc(&degree, groups * sizeof(Count));
  device_alloc(&sorted, groups * sizeof(Count));
  device_alloc(&ids, groups * sizeof(Vertex));
  device_alloc(&order, groups * sizeof(Vertex));
  cudaMemset(degree, 0, groups * sizeof(Count));
  degrees<<<blocks(size, 256 * stride), 256>>>(input, size, degree, shift, stride);
  const bool sampled = !shift && stride > 1;
  const unsigned key_bits = sampled ? 7 : 6;
  Count live = groups;
  if (stride == 1 && !shift && uint64_t(size) * 4 < n) {
    live = active_vertices(degree, ids, groups);
    bucket_degree<true><<<blocks(live, 256), 256>>>(degree, ids, sorted, live, shift);
    std::swap(degree, sorted);
  } else {
    bucket_degree<false><<<blocks(groups, 256), 256>>>(degree, ids, degree, groups, shift, sampled);
  }
  void* temp = nullptr;
  size_t bytes = 0;
  cub::DeviceRadixSort::SortPairs(temp, bytes, degree, sorted, ids, order, live, 0, key_bits);
  device_alloc(&temp, bytes);
  cub::DeviceRadixSort::SortPairs(temp, bytes, degree, sorted, ids, order, live, 0, key_bits);
  device_free(temp);
  invert<<<blocks(live, 256), 256>>>(order, ids, live, groups - live);
  device_free(order);
  device_free(degree);
  device_free(sorted);
  return ids;
}

// Assign low IDs to low-degree vertices so hubs have fewer outgoing
// neighbors in U. Stable sorting preserves input ID order inside each bin.
// Relabeling whole slices leaves the five within-slice bits unchanged.
void orient_and_pack(const PackedEdge* input, PackedEdge* edges, Count size, Ordering ordering,
                     unsigned bits, Vertex n, bool sample_rank = false) {
  if (ordering == Ordering::original) {
    pack_lower<<<blocks(size, 256), 256>>>(input, edges, size, bits, nullptr, 0);
    return;
  }
  const unsigned shift = ordering == Ordering::slices ? 5 : 0;
  const Count stride = sample_rank ? (shift ? 16 : 8) : 1;
  Vertex* ids = rank_groups(input, size, shift, stride, n);
  pack_lower<<<blocks(size, 256), 256>>>(input, edges, size, bits, ids, shift);
  device_free(ids);
}

void upload_edges(const std::vector<EdgeChunk>& chunks, PackedEdge* dest) {
  for (const auto& chunk : chunks) {
    if (chunk.edges.empty()) continue;
    const auto status = cudaMemcpy(dest, chunk.edges.data(), chunk.edges.size() * sizeof(PackedEdge),
                                   cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
      std::cerr << "Edge upload failed: " << cudaGetErrorString(status) << '\n';
      std::exit(EXIT_FAILURE);
    }
    dest += chunk.edges.size();
  }
}

// Store L in triangular strips of K = 32*words source vertices. Each
// destination has adjacent 32-bit masks, one per source slice. Omit the
// destinations preceding the strip. The return value is the offset to
// which k*words must be added, accounting for the omitted prefix.
template <unsigned words>
__device__ Count strip_offset(Count q, Vertex n) {
  return (q * n - (q * (q + 1) / 2) * (32 * words)) * words;
}

template <unsigned words>
__global__ void fill_strips(const PackedEdge* edges, Count size, unsigned bits, Mask* mat, Vertex n) {
  const Count p = thread_index();
  if (p >= size) return;
  const PackedEdge edge = unpack_edge(edges[p], bits);
  const Vertex i = edge >> 32, k = Vertex(edge);
  const Count q = i / (32 * words);
  const Count pos = strip_offset<words>(q, n) + k * words + (i / 32) % words;
  // Unlike sorted L, these masks use the low bit for the first vertex.
  // Coalesce updates to a word within the warp. OR also removes duplicates.
  const unsigned peers = __match_any_sync(__activemask(), pos);
  const Mask merged = __reduce_or_sync(peers, 1u << (i % 32));
  if (p % 32 == unsigned(__ffs(peers) - 1)) atomicOr(mat + pos, merged);
}

// Each bit of qbits and vbits denotes eight consecutive destinations.
// qbits covers an entire strip, vbits covers the 32 middle vertices of
// an A tile. Intersecting them skips B tiles with no possible closure.
template <unsigned words>
__global__ void index_strips(const Mask* mat, Vertex n, Mask* qbits, Mask* vbits) {
  const Count q = blockIdx.y, col = blockIdx.x, t = threadIdx.x;
  const Count stride = n / 256, lane = t % 32, w = t / 32;
  __shared__ Mask bitmap[32][words + 1];
  const Vertex k = col * 256 + 8 * (t / words);
  Mask joined = 0;
  if (k >= q * 32 * words) {
    const Mask* src = mat + strip_offset<words>(q, n) + k * words + t % words;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) joined |= src[i * words];
  }
  bitmap[t / words][t % words] = joined;
  __syncthreads();
  // Transpose so a warp votes over 32 destination groups for one slice.
  joined = bitmap[lane][w];
  const Mask occupied = __ballot_sync(0xffffffff, joined);
  if (!lane) {
    vbits[(q * words + w) * stride + col] = occupied;
    if (occupied) atomicOr(qbits + q * stride + col, occupied);
  }
}

struct NonemptyTile {
  const Mask* qbits;
  __device__ bool operator()(Count tile) const {
    // Each 32-vertex tile spans four consecutive destination bits.
    return qbits[tile / 8] & (15u << (4 * (tile % 8)));
  }
};

// A row represents v, a B column represents k. For each i < v < k the
// common bit i lives in one strip q. Only the tile containing v and the
// warp assigned k can count that bit, and only if the closing edge exists.
template <unsigned words>
__global__ void count_strips(const Mask* mat, Vertex n, const Mask* qbits, const Mask* vbits,
                             const Count* tiles, Count size, unsigned split, TriangleCount* tc_partials) {
  const Count p = (blockIdx.x / split) * blockDim.y + threadIdx.y;
  if (p >= size) return;
  const unsigned t = threadIdx.x, r = t / 4, word = t % 4;
  const Count tile = tiles[p];
  const Count q = tile / (n / 32);
  const Vertex v = (tile % (n / 32)) * 32;
  const Mask* strip_q = mat + strip_offset<words>(q, n);
  const Mask* strip_v = mat + strip_offset<words>(v / (32 * words), n);
  const unsigned offset = r * words + word;
  const Mask* a = strip_q + v * words + offset;
  // Two 16-row A fragments share each B fragment. Both halves of
  // the 32-row tile also share one closing-edge word per destination.
  const Mask bit = 1u << r;
  const Count stride = n / 256, qb = q * stride, vb = (v / 32) * stride;
  // Even the whole warp contributes at most n * 32 * 256 <= 2^31 per tile.
  unsigned result = 0;
  for (Count start = v / 256 + blockIdx.x % split; start < stride; start += 32 * split) {
    const Count idx = start + t * split;
    const Mask matches = idx < stride ? qbits[qb + idx] & vbits[vb + idx] : 0;
    for (Mask sources = __ballot_sync(0xffffffff, matches); sources; sources &= sources - 1) {
      const unsigned lane = __ffs(sources) - 1;
      for (Mask bits = __shfl_sync(0xffffffff, matches, lane); bits; bits &= bits - 1) {
        const Vertex k = (start + lane * split) * 256 + 8 * (__ffs(bits) - 1);
        const Mask* b = strip_q + k * words + offset;
        // A lane owns columns 2*word and 2*word+1 of both results.
        const Mask* gate = strip_v + (k + 2 * word) * words + (v / 32) % words;
        const Mask gate0 = gate[0], gate1 = gate[words];
        #pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
          const Mask row_bit = bit << (h * 16);
          const Mask* half = a + 16 * h * words;
          unsigned c0, c1, c2, c3;
          if constexpr (words == 4) {
            asm("mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc "
                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {0, 0, 0, 0};"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(half[0]), "r"(half[8 * words]), "r"(b[0]));
          } else {
            asm("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0, 0, 0, 0};"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(half[0]), "r"(half[8 * words]), "r"(half[4]), "r"(half[8 * words + 4]),
                  "r"(b[0]), "r"(b[4]));
          }
          result += ((gate0 & row_bit) ? c0 : 0) + ((gate1 & row_bit) ? c1 : 0) +
                    ((gate0 & (row_bit << 8)) ? c2 : 0) + ((gate1 & (row_bit << 8)) ? c3 : 0);
        }
      }
    }
  }
  result = __reduce_add_sync(0xffffffff, result);
  if (!t && result) atomicAdd(tc_partials + blockIdx.x % partial_count, result);
}

struct BatchStats {
  unsigned blocks = 0;
  float preprocessing_ms = 0;
};

template <class Launch>
void measure_count(const Config& config, bool print_info, unsigned total_num_blocks,
                   cudaEvent_t start, cudaEvent_t stop, Launch launch, const BatchStats* batches = nullptr) {
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms_preprocessing = 0.0f;
  cudaEventElapsedTime(&ms_preprocessing, start, stop);

  TriangleCount tc = 0, *tc_partials;
  device_alloc(&tc_partials, partial_count * sizeof(TriangleCount));
  cudaMemset(tc_partials, 0, partial_count * sizeof(TriangleCount));

  const dim3 threads(32, warps_per_block);
  cudaEventRecord(start);
  launch(threads, tc_partials);
  sum_partials<<<1, 256>>>(tc_partials);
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

  cudaMemcpy(&tc, tc_partials, sizeof(TriangleCount), cudaMemcpyDeviceToHost);
  device_free(tc_partials);
  cudaDeviceSynchronize();

  if (print_info) {
    if (batches) {
      total_num_blocks += batches->blocks;
      ms_preprocessing += batches->preprocessing_ms;
      ms -= batches->preprocessing_ms;
    }
    print_summary(config, total_num_blocks, ms_preprocessing, ms, tc);
    print_last_cuda_error(__FILE__, __LINE__, __func__);
  }
}

template <unsigned words>
void count_packed(const PackedEdge* input, Count nnz, unsigned bits, const Config& config,
                  bool print_info, cudaEvent_t start, cudaEvent_t stop) {
  const Vertex n = (N + 255) / 256 * 256;
  const Count groups = n / (32 * words);
  const size_t length = size_t(groups) * (groups + 1) / 2 * 32 * words * words;
  Mask *mat, *qbits, *vbits;
  device_alloc(&mat, length * sizeof(Mask));
  cudaMemset(mat, 0, length * sizeof(Mask));
  const size_t index_bytes = size_t(groups) * (n / 256) * sizeof(Mask);
  device_alloc(&qbits, index_bytes);
  cudaMemset(qbits, 0, index_bytes);
  device_alloc(&vbits, size_t(n / 32) * (n / 256) * sizeof(Mask));
  fill_strips<words><<<blocks(nnz, 256), 256>>>(input, nnz, bits, mat, n);
  index_strips<words><<<dim3(n / 256, groups), words * 32>>>(mat, n, qbits, vbits);
  Count* tiles;
  const Count total = groups * (n / 32);
  const Count size = select_tiles(NonemptyTile{qbits}, total, tiles);
  // Spread long rows across more warps when few tiles supply work.
  const unsigned split = std::min(n / 256, size < total / 4 ? 16u : 8u);
  const unsigned grid = blocks(size, warps_per_block) * split;
  measure_count(config, print_info, grid, start, stop, [&](dim3 threads, TriangleCount* partials) {
    count_strips<words><<<grid, threads>>>(mat, n, qbits, vbits, tiles, size, split, partials);
  });
  device_free(tiles);
  device_free(vbits);
  device_free(qbits);
  device_free(mat);
}

// One slot stores a 128 x 16 tile of L, including both 8-column B halves.
// The slot is shared by all three roles (A, B and closing-edge bitmap).
// The key is (source strip, destination tile). A real key never uses bit 63.
using TileKey = unsigned long long;
constexpr TileKey empty_tile = ~TileKey{0};
constexpr unsigned max_probes = 96;
constexpr unsigned tile_words = 16 * 4;

struct TileStorage {
  Mask* mat;
  Mask* active;

  __device__ Mask* data(Count slot) const {
    return mat + size_t(slot) * tile_words;
  }

  void allocate(Count size) {
    const size_t bytes = size_t(size) * tile_words * sizeof(Mask);
    device_alloc(&mat, bytes);
    cudaMemset(mat, 0, bytes);
    device_alloc(&active, size * sizeof(Mask));
    cudaMemset(active, 0, size * sizeof(Mask));
  }

  void release() {
    device_free(mat);
    device_free(active);
  }
};

struct SparseStrips : TileStorage {
  TileKey* keys;
  Mask* filter;
  Count capacity;
  Count filter_size;

  // Neighboring destination tiles share one word. Hash only the strip
  // so nearby lookups stay coalesced. Different strips may share bits,
  // so a hit still requires an exact key comparison. One wrap suffices
  // because this path requires N <= nnz and each word spans 512 IDs.
  __device__ Count filter_word(TileKey key) const {
    const unsigned base = __umulhi(unsigned(key >> 32) * 2654435769u, filter_size);
    const unsigned pos = base + (Vertex(key) >> 5);
    return pos < filter_size ? pos : pos - filter_size;
  }

  __device__ Count hash(TileKey key) const {
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ull;
    return __umulhi(unsigned(key >> 32), capacity);
  }

  // Triangular probing. The capacity is always larger than max_probes.
  __device__ Count next(Count slot, unsigned attempt) const {
    slot += attempt + 1;
    return slot < capacity ? slot : slot - capacity;
  }

  __device__ Count find(TileKey key) const {
    if (!(filter[filter_word(key)] & (1u << (key & 31)))) return UINT32_MAX;
    Count slot = hash(key);
    for (unsigned attempt = 0; attempt < max_probes; ++attempt) {
      const TileKey found = keys[slot];
      if (found == key) return slot;
      if (found == empty_tile) break;
      slot = next(slot, attempt);
    }
    return UINT32_MAX;
  }
};

struct alignas(16) StripTile {
  Count slot;
  Vertex q, v;
  Mask active;
};

__device__ uint2 strip_endpoints(PackedEdge edge, const Vertex* rank) {
  const Vertex a = edge >> 32, b = Vertex(edge);
  const Vertex x = rank[a >> 7] * 128 + (a & 127);
  const Vertex y = rank[b >> 7] * 128 + (b & 127);
  return {min(x, y), max(x, y)};
}

// Two bits per 16-vertex source group indicate occupied destination halves.
__device__ Mask tile_flag(Vertex i, Vertex k) {
  return 1u << (((i >> 4) & 7) * 2 + ((k >> 3) & 1));
}

__device__ Count tile_pos(Vertex i, Vertex k) {
  return (k & 15) * 4 + ((i >> 5) & 3);
}

// For compact directories, one bit per possible (q,v) replaces the
// hash table. The exclusive prefix of word populations indexes only
// occupied payloads, in order by strip and then destination.
struct BitmapStrips : TileStorage {
  Count stride;  // Bitmap words per strip, 512 destinations per word.
  Mask* occupied;
  Count* offsets;

  __device__ Count find(TileKey key) const {
    const Count word = Count(key >> 32) * stride + (Vertex(key) >> 5);
    const Mask bits = occupied[word], flag = 1u << (key & 31);
    if (!(bits & flag)) return UINT32_MAX;
    return offsets[word] + __popc(bits & (flag - 1));
  }
};

template <bool mark>
__global__ void bitmap_tiles(const PackedEdge* edges, Count size, const Vertex* rank,
                             BitmapStrips strips, StripTile* tiles) {
  const Count p = thread_index();
  if (p >= size) return;
  const PackedEdge edge = edges[p];
  // Pairs in the same 16 x 16 block stay together under strip ranking.
  // Only the first one needs to set the occupancy bit.
  constexpr PackedEdge local = (PackedEdge{15} << 32) | 15u;
  if (mark && p && !((edges[p - 1] ^ edge) & ~local)) return;
  const auto [i, k] = strip_endpoints(edge, rank);
  const Count q = i >> 7, v = k >> 4;
  if constexpr (mark) {
    const Count word = q * strips.stride + (v >> 5);
    const unsigned peers = __match_any_sync(__activemask(), word);
    const Mask bits = __reduce_or_sync(peers, 1u << (v & 31));
    if (p % 32 == unsigned(__ffs(peers) - 1)) atomicOr(strips.occupied + word, bits);
    return;
  }
  const TileKey key = (TileKey(q) << 32) | v;
  const unsigned peers = __match_any_sync(__activemask(), key);
  const Count slot = strips.find(key);
  const Mask flags = __reduce_or_sync(peers, tile_flag(i, k));
  // The first update installs the descriptor. Copy final flags after
  // all warps have completed their OR operations.
  if (p % 32 == unsigned(__ffs(peers) - 1) && !atomicOr(strips.active + slot, flags))
    tiles[slot] = {slot, q, v, 0};
  atomicOr(strips.data(slot) + tile_pos(i, k), 1u << (i & 31));
}

__global__ void finish_bitmap(BitmapStrips strips, StripTile* tiles, Count size,
                              Count groups, Count* starts) {
  const Count p = thread_index();
  if (p < size) tiles[p].active = strips.active[p];
  if (p <= groups) starts[p] = strips.offsets[p * strips.stride];
}

// Relabel entire strips and preserve the 7 low bits. One lane claims the
// shared slot for all edges of a tile within the warp. The tile is zeroed
// before launch so simultaneous insertions only need atomic OR operations.
template <bool aggregate>
__global__ void insert_tiles(const PackedEdge* edges, Count size, const Vertex* rank,
                             SparseStrips strips, Count* counts, Count* failed) {
  const Count p = thread_index();
  if (p >= size) return;
  const auto [i, k] = strip_endpoints(edges[p], rank);
  const Count q = i >> 7;
  const TileKey key = (TileKey(q) << 32) | (k >> 4);
  const unsigned peers = __match_any_sync(__activemask(), key);
  const unsigned leader = __ffs(peers) - 1;
  const Mask flags = __reduce_or_sync(peers, tile_flag(i, k));
  Count slot = strips.hash(key);
  // Only the leader walks the probe chain. Once a key has been
  // published it never changes. A relaxed load then suffices for hits,
  // since payloads are initialized before launch and updated atomically.
  if (p % 32 == leader) {
    for (unsigned attempt = 0;; ++attempt) {
      if (attempt == max_probes || (attempt == 12 && atomicAdd(failed, 0u))) {
        atomicExch(failed, 1u);
        slot = UINT32_MAX;
        break;
      }
      cuda::atomic_ref<TileKey, cuda::thread_scope_device> entry(strips.keys[slot]);
      TileKey old = entry.load(cuda::memory_order_relaxed);
      if (old == empty_tile && entry.compare_exchange_strong(old, key, cuda::memory_order_relaxed)) {
        atomicAdd(counts + q, 1u);
        break;
      }
      if (old == key) break;
      slot = strips.next(slot, attempt);
    }
    if (slot != UINT32_MAX) atomicOr(strips.active + slot, flags);
  }
  slot = __shfl_sync(peers, slot, leader);
  if (slot == UINT32_MAX) return;
  const Count pos = tile_pos(i, k);
  if constexpr (aggregate) {
    const unsigned same = __match_any_sync(peers, pos);
    const Mask value = __reduce_or_sync(same, 1u << (i & 31));
    if (p % 32 == unsigned(__ffs(same) - 1)) atomicOr(strips.data(slot) + pos, value);
  } else {
    atomicOr(strips.data(slot) + pos, 1u << (i & 31));
  }
}

// Scatter each occupied slot once. Decrementing the exclusive ends in
// place leaves the CSR starts, with the final sentinel still equal to size.
__global__ void scatter_tiles(SparseStrips strips, Count* ends, StripTile* tiles) {
  const Count slot = thread_index();
  if (slot >= strips.capacity) return;
  const TileKey key = strips.keys[slot];
  if (key == empty_tile) return;
  const Vertex q = key >> 32;
  atomicOr(strips.filter + strips.filter_word(key), 1u << (key & 31));
  tiles[atomicSub(ends + q, 1u) - 1] = {slot, q, Vertex(key), strips.active[slot]};
}

// For each A(q,v), find B(q,k) and the gate (j,k), j = strip(v).
// Tile IDs v and k are in units of 16 vertices. Within a diagonal tile
// the exact gate still enforces v < k, just as in count_strips.
template <class Strips>
__global__ void count_sparse_strips(Strips strips, const Count* starts, const StripTile* tiles,
                                    Count size, unsigned split, TriangleCount* tc_partials) {
  const Count p = (blockIdx.x / split) * blockDim.y + threadIdx.y;
  if (p >= size) return;
  const unsigned t = threadIdx.x, row = t / 4, word = t % 4;
  const StripTile tile = tiles[p];
  const Vertex q = tile.q, v = tile.v, j = v / 8;
  const Count sq = starts[q], eq = starts[q + 1], sj = starts[j], ej = starts[j + 1];
  // Scan the shorter list. On a tie, check the gate before probing q.
  const bool scan_j = ej - sj <= eq - sq;
  const Count begin = (scan_j ? sj : sq) + (blockIdx.x % split) * 32;
  const Count end = scan_j ? ej : eq;
  if (begin >= end) return;
  const Mask* a = strips.data(tile.slot);
  const Mask a0 = a[t], a1 = a[t + 32];
  const Mask bit = 1u << ((v % 2) * 16 + row);
  // Expand each occupied source group in A to both halves of B.
  const Mask present = ((tile.active | (tile.active >> 1)) & 0x5555u) * 3;
  const unsigned shift = (v & 7) * 2;
  TriangleCount result = 0;
  for (Count base = begin; base < end; base += 32 * split) {
    const Count pos = base + t;
    Count b = 0, g = 0;
    unsigned hits = 0;
    if (pos < end) {
      const StripTile other = tiles[pos];
      const Vertex k = other.v;
      const Mask gates = (other.active >> shift) & 3;
      if (k >= v && (scan_j ? gates : (other.active & present))) {
        const Count dst = q == j ? other.slot : strips.find((TileKey(scan_j ? q : j) << 32) | k);
        if (dst != UINT32_MAX) {
          b = scan_j ? dst : other.slot;
          g = scan_j ? other.slot : dst;
          hits = scan_j ? gates : ((strips.active[g] >> shift) & 3);
          const Mask common = (scan_j ? strips.active[b] : other.active) & present;
          hits &= unsigned((common & 0x5555) != 0) | (unsigned((common & 0xaaaa) != 0) << 1);
        }
      }
    }
    // A batch contains at most 32 tiles x 2 MMAs x 4 outputs per lane.
    unsigned subtotal = 0;
    for (Mask valid = __ballot_sync(0xffffffff, hits); valid; valid &= valid - 1) {
      const unsigned lane = __ffs(valid) - 1;
      const Mask* matB = strips.data(__shfl_sync(0xffffffff, b, lane));
      const Mask* gate = strips.data(__shfl_sync(0xffffffff, g, lane));
      const unsigned halves = __shfl_sync(0xffffffff, hits, lane);
      #pragma unroll
      for (unsigned h = 0; h < 2; ++h) {
        if (!(halves & (1u << h))) continue;
        const Mask* closure = gate + h * 32 + 8 * word + (v / 2) % 4;
        const Mask gate0 = closure[0], gate1 = closure[4];
        unsigned c0, c1, c2, c3;
        asm("mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc "
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {0, 0, 0, 0};"
            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
            : "r"(a0), "r"(a1), "r"(matB[h * 32 + t]));
        subtotal += ((gate0 & bit) ? c0 : 0) + ((gate1 & bit) ? c1 : 0) +
                    ((gate0 & (bit << 8)) ? c2 : 0) + ((gate1 & (bit << 8)) ? c3 : 0);
      }
    }
    result += subtotal;
  }
  for (int delta = 16; delta; delta /= 2)
    result += __shfl_down_sync(0xffffffff, result, delta);
  if (!t && result) atomicAdd(tc_partials + blockIdx.x % partial_count, result);
}

template <class Strips>
void launch_strips(Strips strips, const Count* starts, const StripTile* tiles, Count size,
                   const Config& config, bool print_info, cudaEvent_t start, cudaEvent_t stop) {
  const unsigned split = size < 65536 ? 4 : 1;
  const unsigned grid = blocks(size, warps_per_block) * split;
  measure_count(config, print_info, grid, start, stop, [&](dim3 threads, TriangleCount* partials) {
    count_sparse_strips<<<grid, threads>>>(strips, starts, tiles, size, split, partials);
  });
}

bool try_bitmap_strips(const PackedEdge* input, Count nnz, Count capacity, Count groups, Count stride,
                       const Config& config, bool print_info, cudaEvent_t start, cudaEvent_t stop) {
  BitmapStrips strips{};
  strips.stride = stride;
  const Count words = groups * stride;
  device_alloc(&strips.occupied, words * sizeof(Mask));
  cudaMemset(strips.occupied, 0, words * sizeof(Mask));
  device_alloc(&strips.offsets, (words + 1) * sizeof(Count));
  cudaMemset(strips.offsets, 0, sizeof(Count));
  Vertex* rank = rank_groups(input, nnz, 7, 128, N);
  bitmap_tiles<true><<<blocks(nnz, 256), 256>>>(input, nnz, rank, strips, nullptr);
  inclusive_sum(thrust::make_transform_iterator(strips.occupied, Popc_Custom{}),
                strips.offsets + 1, words);
  Count size;
  const auto status = cudaMemcpy(&size, strips.offsets + words, sizeof(size), cudaMemcpyDeviceToHost);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  if (size <= capacity) {
    strips.allocate(size);
    StripTile* tiles;
    device_alloc(&tiles, size * sizeof(StripTile));
    bitmap_tiles<false><<<blocks(nnz, 256), 256>>>(input, nnz, rank, strips, tiles);
    Count* starts;
    device_alloc(&starts, (groups + 1) * sizeof(Count));
    finish_bitmap<<<blocks(std::max(groups + 1, size), 256), 256>>>(strips, tiles, size, groups, starts);
    launch_strips(strips, starts, tiles, size, config, print_info, start, stop);
    device_free(starts);
    device_free(tiles);
    strips.release();
  }
  device_free(rank);
  device_free(strips.offsets);
  device_free(strips.occupied);
  return size <= capacity;
}

// Capacity is linear in input entries. A failed insertion invalidates the
// whole table. The caller still owns the original input for exact fallback.
bool try_sparse_strips(const PackedEdge* input, Count nnz, Count capacity, bool resident,
                       const Config& config, bool print_info, cudaEvent_t start, cudaEvent_t stop) {
  const Count groups = (N - 1) / 128 + 1;
  const Count stride = (groups + 3) / 4;
  // Budget one pair of occupancy and offset words per three input edges.
  // Unlike the hash table, the bitmap reveals the exact number of
  // occupied tiles before allocation. Allow up to 276 / 16 bytes per
  // input record for masks, flags and descriptors on resident graphs.
  if (uint64_t(groups) * stride <= nnz / 3)
    return try_bitmap_strips(input, nnz, resident ? nnz / 16 : capacity, groups, stride,
                             config, print_info, start, stop);

  SparseStrips strips{};
  strips.capacity = capacity;
  device_alloc(&strips.keys, capacity * sizeof(TileKey));
  cudaMemset(strips.keys, 0xff, capacity * sizeof(TileKey));
  strips.allocate(capacity);

  Count *counts, *ends;
  device_alloc(&counts, (groups + 2) * sizeof(Count));
  cudaMemset(counts, 0, (groups + 2) * sizeof(Count));
  // Sample one edge per 128 entries to rank 128-vertex strips.
  Vertex* rank = rank_groups(input, nnz, 7, 128, N);
  // For small tables, direct payload updates cost less than the
  // second warp match. Combine updates for larger working sets.
  const auto insert = capacity < (1u << 19) ? insert_tiles<false> : insert_tiles<true>;
  insert<<<blocks(nnz, 256), 256>>>(input, nnz, rank, strips, counts, counts + groups + 1);
  device_free(rank);
  device_alloc(&ends, (groups + 2) * sizeof(Count));
  // The last two scan values are the tile count and that count plus
  // the overflow flag. Transfer both in one synchronization.
  inclusive_sum(counts, ends, groups + 2);
  device_free(counts);
  Count status[2];
  const auto error = cudaMemcpy(status, ends + groups, sizeof(status), cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  const Count size = status[0];
  const bool complete = size == status[1];
  if (complete) {
    // At higher load a false positive leads to more probes. Spend one
    // word per slot there and one word per four slots for lighter tables.
    strips.filter_size = size * 2 >= capacity ? capacity : capacity / 4;
    const size_t filter_bytes = strips.filter_size * sizeof(Mask);
    device_alloc(&strips.filter, filter_bytes);
    cudaMemset(strips.filter, 0, filter_bytes);
    StripTile* tiles;
    device_alloc(&tiles, size * sizeof(StripTile));
    scatter_tiles<<<blocks(capacity, 256), 256>>>(strips, ends, tiles);
    launch_strips(strips, ends, tiles, size, config, print_info, start, stop);
    device_free(tiles);
    device_free(strips.filter);
  }
  device_free(ends);
  device_free(strips.keys);
  strips.release();
  return complete;
}

// Chunk boundaries may cut through a run. UpperWork tests the previous
// global edge and reads to the true end of the run, so only its head
// emits work. The two sort buffers together need at most 4 GiB.
void count_batches(UpperWork upper, Count nnz, unsigned bits, const Mask* mask_l,
                   const Vertex* rows_l, const Count* set_ptr_l, const uint2* directory,
                   dim3 threads, TriangleCount* partials, BatchStats& stats) {
  // Dense graphs revisit many entries per column. Limit the sorted
  // working set there. Sparse graphs benefit from grouping more tasks.
  const Count chunk = nnz / N >= 256 ? 1u << 25 : 1u << 27;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  for (Count p = 0; p < nnz; p += chunk) {
    cudaEventRecord(start);
    MaskWork* tasks;
    const Count size = select_work(upper, std::min(nnz - p, chunk), tasks, p);
    if (size >= 65536) group_work(tasks, size, bits - 5);
    // Charge task construction and sorting to preprocessing, including
    // the device-to-host size transfer inside select_work.
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float elapsed = 0;
    cudaEventElapsedTime(&elapsed, start, stop);
    stats.preprocessing_ms += elapsed;
    if (size) {
      const unsigned grid = blocks(size, warps_per_block * residual_width);
      stats.blocks += grid;
      count_residual<<<grid, threads>>>(tasks, mask_l, rows_l, set_ptr_l, upper.nnz_idxs,
                                        partials, size, directory, N);
    }
    device_free(tasks);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

void count_triangles(const std::vector<EdgeChunk>& chunks, const Config& config,
                     const PackedEdge* resident, bool print_info) {
  Count nnz = config.input_edges;
  if (nnz == 0) {
    if (print_info) print_summary(config, 0, 0, 0, 0);
    return;
  }
  PackedEdge* edges = nullptr;
  if (!resident) {
    device_alloc(&edges, nnz * sizeof(PackedEdge));
    upload_edges(chunks, edges);
  }
  const PackedEdge* input = resident ? resident : edges;

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  auto [ordering, words, peel, capacity, sample_rank] =
      select_traversal(input, nnz, resident != nullptr);
  if (capacity && try_sparse_strips(input, nnz, capacity, resident != nullptr, config,
                                    print_info, start, stop)) {
    if (edges) device_free(edges);
    return;
  }
  // If the full input cannot stay resident, bound the working set of
  // the row traversal. Sparse strips, when successful, bypass this path.
  const bool batched = !resident && N <= nnz && nnz >= 500000000;
  if (batched) ordering = Ordering::vertices;
  else if (!resident) sample_rank = false;
  if (resident) device_alloc(&edges, nnz * sizeof(PackedEdge));
  // Peeling compacts IDs for this run only. The resident input and
  // its padded dimension are shared by warmup and timed runs.
  Vertex n = N;
  if (peel && resident) {
    nnz = peel_edges(input, edges, nnz, n);
    if (!nnz) {
      device_free(edges);
      measure_count(config, print_info, 0, start, stop, [](dim3, TriangleCount*) {});
      return;
    }
    input = edges;
  }
  const unsigned bits = 32 - __builtin_clz(n - 1);
  if (words) {
    const bool ranked = ordering == Ordering::vertices;
    if (ranked) orient_and_pack(input, edges, nnz, ordering, bits, n);
    else device_free(edges);
    const auto count = words == 4 ? count_packed<4> : count_packed<8>;
    count(ranked ? edges : input, nnz, ranked ? bits : 0, config, print_info, start, stop);
    if (ranked) device_free(edges);
    return;
  }
  // A bounded, sorted input already supplies U. Build only L in this case.
  const bool ordered = resident && ordering == Ordering::original && bits <= 27 && nnz >= 32768 &&
                       check_edges<true>(resident, nnz);
  // Reserve the alternate edge buffer, lower keys and masks together.
  // CUB swaps the two edge buffers. Once U is sorted, the spare buffer
  // holds both 32-bit row arrays. Keep the allocation bases for cleanup.
  PackedEdge* const input_storage = edges;
  PackedEdge* workspace = nullptr;
  EdgeScratch scratch;
  GlobalIndex* lower_keys = nullptr;
  Mask* lower_masks = nullptr;
  if (batched) {
    device_alloc(&workspace, size_t(nnz) * (sizeof(PackedEdge) + sizeof(GlobalIndex) + sizeof(Mask)));
    scratch.alternate = workspace;
    lower_keys = workspace + nnz;
    lower_masks = reinterpret_cast<Mask*>(lower_keys + nnz);
  }
  // Delay compaction to skip five low radix bits. The tiled path
  // needs only the OR reduction, even for repeated and reversed edges.
  // Compact early on the low-memory path to bound subsequent allocations.
  const bool defer_unique = resident;
  if (ordered) {
    Count* offsets = group_offsets(input, nnz, 32, n);
    order_lower<<<n / 32, sort_threads>>>(input, edges, offsets, bits);
    device_free(offsets);
  } else {
    orient_and_pack(input, edges, nnz, ordering, bits, n, sample_rank);
    radix_sort(edges, nnz, defer_unique ? 5 : 0, 2 * bits, scratch);
    if (!defer_unique) nnz = unique(edges, nnz, scratch);
  }

  // Algorithm 3, step 2. idxs_l packs (j, k) for the CSC of L.
  auto [idxs_l, mask_l, compressed_size_l] = reduce_by_key(
      thrust::make_transform_iterator(edges, LowerKey{bits}),
      thrust::make_transform_iterator(edges, LaneMask{}), nnz, Or_Custom{}, lower_keys, lower_masks);
  // The lower OR reduction tolerates duplicate edges. After a stable
  // source sort, identical edges are consecutive and U can be deduplicated.
  // Use rectangular intersections when at least four entries share each
  // lower mask on average. Per-vertex ordering can scatter the middle
  // vertices across many tiles, so retain the row traversal there.
  const bool tiled = ordering != Ordering::vertices && compressed_size_l <= nnz / 4;
  unsigned packed_bits = 0;
  if (ordered || tiled) {
    device_free(edges);
    edges = nullptr;
  } else {
    packed_bits = sort_upper(edges, nnz, bits, scratch, n);
    if (defer_unique) nnz = unique(edges, nnz, scratch);
  }
  const PackedEdge* upper_edges = ordered ? resident : edges;
  Vertex* rows_l = reinterpret_cast<Vertex*>(scratch.alternate);
  if (!batched) device_alloc(&rows_l, compressed_size_l * sizeof(Vertex));
  Count* set_ptr_l;
  device_alloc(&set_ptr_l, (n / 32 + 1) * sizeof(Count));
  cudaMemset(set_ptr_l, 0, (n / 32 + 1) * sizeof(Count));
  unpack_lower<<<blocks(compressed_size_l, 256), 256>>>(idxs_l, rows_l, set_ptr_l + 1, compressed_size_l);
  fill_empty_groups(set_ptr_l + 1, n / 32);

  const bool degree_ranked = ordering == Ordering::vertices;
  uint2* directory = nullptr;
  if (resident || tiled || batched) {
    const size_t bytes = compressed_size_l * sizeof(uint2);
    if (batched) {
      // Unpacking consumed idxs_l on this stream. Reuse its allocation
      // for the directory, even when the pool has no large spare block.
      static_assert(sizeof(GlobalIndex) == sizeof(uint2));
      directory = reinterpret_cast<uint2*>(idxs_l);
    } else {
      device_alloc(&directory, bytes);
    }
    cudaMemset(directory, 0, bytes);
    if (batched) {
      index_columns<<<blocks(n, 256), 256>>>(mask_l, rows_l, set_ptr_l, directory, n);
    } else {
      const auto build_index = degree_ranked ? index_lower<true> : index_lower<false>;
      build_index<<<blocks(compressed_size_l, 256), 256>>>(
          mask_l, idxs_l, set_ptr_l, directory, compressed_size_l, n);
    }
  }
  Count* tiles = nullptr;
  Count tile_count = 0;
  Vertex* nnz_idxs = nullptr;
  MaskWork* work = nullptr;
  HubMasks hubs;
  Count* row_ends = nullptr;
  Count compressed_size_u = 0;
  unsigned total_num_blocks;
  auto kernel = degree_ranked
      ? (directory ? count_masks<true> : count_masks<true, false>)
      : (directory ? count_masks<false> : count_masks<false, false>);
  if (tiled) {
    tile_count = select_tiles(TileStart{idxs_l}, compressed_size_l, tiles);
    total_num_blocks = blocks(tile_count, warps_per_block);
  } else {
    if (!batched) device_free(idxs_l);

    // Algorithm 3, steps 3–5. idxs_u packs (i, j) for the CSR of U.
    // The fused path emits nonempty tasks directly from sorted runs.
    // Keep the original reduction for the other traversal formats.
    if (batched) nnz_idxs = rows_l + nnz;
    else device_alloc(&nnz_idxs, nnz * sizeof(Vertex));
    // A batched graph can shrink below n during duplicate removal.
    // UpperWork still addresses row_ends by vertex ID.
    const bool dense = batched || n <= nnz;
    if (dense) device_alloc(&row_ends, n * sizeof(Count));
    extract_neighbors<<<blocks(nnz, 256), 256>>>(upper_edges, nnz_idxs, row_ends, nnz, packed_bits);

    const bool fused = batched || (degree_ranked && resident && dense && nnz >= 8000000);
    if (fused) {
      hubs = choose_hubs(upper_edges, nnz, packed_bits, row_ends, n);
      if (hubs.mat)
        fill_hubs<<<blocks(nnz, 256), 256>>>(upper_edges, nnz, packed_bits, hubs);
      if (!batched) {
        compressed_size_u = select_work({upper_edges, row_ends, nnz_idxs, hubs.region, packed_bits},
                                        nnz, work);
        device_free(row_ends);
        device_free(edges);
      }
    } else {
      GlobalIndex* idxs_u;
      Mask* mask_u;
      std::tie(idxs_u, mask_u, compressed_size_u) = reduce_by_key(
          thrust::make_transform_iterator(upper_edges, UpperKey{packed_bits}),
          thrust::make_transform_iterator(upper_edges, LaneMask{packed_bits ? 5u : 0u}), nnz, Or_Custom{});
      if (!ordered) device_free(edges);
      Count* nnz_long;
      device_alloc(&nnz_long, compressed_size_u * sizeof(Count));
      inclusive_sum(thrust::make_transform_iterator(mask_u, Popc_Custom{}), nnz_long, compressed_size_u);
      if (!dense) {
        device_alloc(&row_ends, compressed_size_u * sizeof(Count));
        scan_row_ends({idxs_u, nnz_long, compressed_size_u}, row_ends);
      }

      device_alloc(&work, compressed_size_u * sizeof(MaskWork));
      build_work<<<blocks(compressed_size_u, 256), 256>>>(nnz_long, row_ends, dense, mask_u,
          idxs_u, work, compressed_size_u, set_ptr_l, rows_l, nnz_idxs);
      device_free(nnz_long);
      device_free(row_ends);
      device_free(idxs_u);
      device_free(mask_u);
    }
    // Long lists with scattered IDs benefit from reusing one lower column
    // across nearby warps. Short or already local lists rarely repay the sort.
    const bool grouped = degree_ranked && resident && compressed_size_u >= 65536;
    // Only locality depends on the sort. For 17- or 18-bit column
    // IDs, sharing a bucket across two or four columns saves a radix
    // pass. Each task carries the full j for the exact intersection.
    const unsigned column_bits = bits - 5;
    const bool short_key = fused && column_bits >= 17 && column_bits <= 18;
    if (grouped) group_work(work, compressed_size_u, short_key ? 16 : column_bits);
    // Amortize warp setup on short lists and modest working sets. Keep
    // long, irregular lists independent when the index is large.
    const bool share = grouped && (compressed_size_u >= nnz - nnz / 5 ||
                                   (compressed_size_l <= (1u << 24) && compressed_size_l > nnz / 4));
    const unsigned width = fused ? residual_width : (degree_ranked && !share ? 1 : shared_width);
    total_num_blocks = blocks(compressed_size_u, warps_per_block * width);
    if (fused) kernel = count_residual;
    else if (share) kernel = count_masks<true, true, shared_width>;
  }
  const dim3 hub_grid(hubs.region.width / 32, hubs.region.band / (8 * warps_per_block));
  const unsigned all_blocks = total_num_blocks + hub_grid.x * hub_grid.y;
  BatchStats stats;
  measure_count(config, print_info, all_blocks, start, stop, [&](dim3 threads, TriangleCount* tc_partials) {
    if (hubs.mat) count_hubs<<<hub_grid, threads>>>(hubs, tc_partials);
    if (batched) {
      count_batches({upper_edges, row_ends, nnz_idxs, hubs.region, packed_bits}, nnz, bits,
                    mask_l, rows_l, set_ptr_l, directory, threads, tc_partials, stats);
    } else if (tiled) {
      count_tiles<<<total_num_blocks, threads>>>(tiles, tile_count, idxs_l, mask_l, rows_l, set_ptr_l,
                                                 directory, n, tc_partials);
    } else if (total_num_blocks) {
      kernel<<<total_num_blocks, threads>>>(work, mask_l, rows_l, set_ptr_l, nnz_idxs, tc_partials,
                                           compressed_size_u, directory, n);
    }
  }, &stats);

  if (hubs.mat) device_free(hubs.mat);
  device_free(set_ptr_l);
  if (batched) {
    device_free(row_ends);
    device_free(input_storage);
    device_free(workspace);
    return;
  }
  if (tiled) {
    device_free(tiles);
    device_free(idxs_l);
  } else {
    device_free(work);
    device_free(nnz_idxs);
  }
  device_free(mask_l);
  device_free(rows_l);
  if (directory) device_free(directory);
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
  try {
    config.input_edges = read_mtx(config.input_file, chunks, config.input_vertices);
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

  // Budget for full-size work arrays and CUB scratch before retaining an
  // extra input copy and the lookup directory. Otherwise pack in place.
  const Count nnz = config.input_edges;
  PackedEdge* resident = nullptr;
  size_t free_bytes, total_bytes;
  constexpr size_t bytes_per_edge = 80;
  if (N <= nnz && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
      nnz * bytes_per_edge < free_bytes) {
    device_alloc(&resident, nnz * sizeof(PackedEdge));
    upload_edges(chunks, resident);
  }

  // Warmup
  count_triangles(chunks, config, resident, false);

  // Benchmark
  cudaProfilerStart();
  count_triangles(chunks, config, resident, true);
  cudaProfilerStop();
  if (resident) device_free(resident);

  return 0;
}
