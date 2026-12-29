#include <cuda_profiler_api.h>
#include "../common/tiles.cuh"
#include <cub/version.cuh>
#include <cuda/atomic>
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
  Vertex padded_vertices() const { return (input_vertices + 31u) & ~31u; }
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

void print_summary(const Config& config, uint64_t total_num_blocks, float ms_preprocessing, float ms,
                   TriangleCount tc) {
  const double total_ms = static_cast<double>(ms_preprocessing) + ms;
  const double triangles_per_sec = ms > 0.0f ? tc * 1000.0 / ms : 0.0;
  const double input_edges_per_sec = total_ms > 0.0 ? config.input_edges * 1000.0 / total_ms : 0.0;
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
      "Input Edges/sec    : %.2f\n"
      "============================================================\n",
      config.input_file.c_str(), config.input_edges, config.input_vertices, total_num_blocks,
      ms_preprocessing, ms, total_ms, tc, triangles_per_sec, input_edges_per_sec);
}

void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << "CUDA error: " << cudaGetErrorString(status) << '\n';
    std::exit(EXIT_FAILURE);
  }
}

void upload_edges(const std::vector<EdgeChunk>& chunks, PackedEdge* dest) {
  for (const auto& chunk : chunks) {
    if (chunk.edges.empty()) continue;
    check_cuda(cudaMemcpy(dest, chunk.edges.data(), chunk.edges.size() * sizeof(PackedEdge),
                          cudaMemcpyHostToDevice));
    dest += chunk.edges.size();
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

struct Popc_Custom {
  template <typename T>
  __device__ T operator()(const T& a) const {
    return __popc(a);
  }
};

__global__ void group_ends(const PackedEdge* edges, Count size, unsigned bits, Count* ends) {
  const Count i = thread_index();
  if (i >= size) return;
  const Vertex group = edges[i] >> (bits + 7);
  if (i + 1 == size || edges[i + 1] >> (bits + 7) != group) ends[group] = i + 1;
}

constexpr unsigned sort_threads = 128;
constexpr unsigned keys_per_thread = 8;
constexpr Count group_capacity = sort_threads * keys_per_thread;

// The block sort needs strictly increasing (source, destination) edges and
// bounded groups. A sorted group overflows if two entries group_capacity
// apart share the high 25 source bits.
__global__ void detect_violation(const PackedEdge* edges, Count size, Count* flag) {
  for (Count base = blockIdx.x * blockDim.x; base < size - 1; base += gridDim.x * blockDim.x) {
    const Count i = base + threadIdx.x;
    bool bad = false;
    if (i + 1 < size) {
      bad = edges[i] >= edges[i + 1];
      if (i + group_capacity < size)
        bad |= (edges[i] >> 39) == (edges[i + group_capacity] >> 39);
    }
    if (__syncthreads_or(bad)) {
      if (threadIdx.x == 0) atomicExch(flag, 1u);
      return;
    }
  }
}

bool can_sort_by_slice(const PackedEdge* edges, Count size) {
  Count* flag;
  device_alloc(&flag, sizeof(Count));
  cudaMemset(flag, 0, sizeof(Count));
  detect_violation<<<4096, 256>>>(edges, size, flag);
  Count bad;
  const auto status = cudaMemcpy(&bad, flag, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(flag);
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  return !bad;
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
  const unsigned pad = (PackedEdge{1} << (bits + 7)) - 1;
  unsigned keys[keys_per_thread];
  #pragma unroll
  for (unsigned j = 0; j < keys_per_thread; ++j) {
    const unsigned i = threadIdx.x + sort_threads * j;
    const PackedEdge edge = i < size ? edges[first + i] : 0;
    keys[j] = i < size ? (static_cast<Vertex>(edge) << 7) | ((edge >> 32) & 127) : pad;
  }
  Sort(storage).SortBlockedToStriped(keys, 0, bits + 7);
  #pragma unroll
  for (unsigned j = 0; j < keys_per_thread; ++j) {
    const unsigned i = threadIdx.x + sort_threads * j;
    if (i < size) packed[first + i] = (PackedEdge{col} << (bits + 7)) | keys[j];
  }
}

Count* group_offsets(const PackedEdge* edges, Count size, unsigned bits, Vertex n) {
  const Count groups = (n - 1) / 128 + 1;
  Count* offsets;
  device_alloc(&offsets, (groups + 1) * sizeof(Count));
  cudaMemset(offsets, 0, (groups + 1) * sizeof(Count));
  group_ends<<<blocks(size, 256), 256>>>(edges, size, bits, offsets + 1);
  fill_empty_groups(offsets + 1, groups);
  return offsets;
}

enum class Ordering { original, slices, vertices };

struct Traversal {
  Ordering order;
  bool peel = false;  // Remove degree-one endpoints before ranking.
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
                             bool resident, Count size, Traversal* result) {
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
    // Prune leaves before ranking highly skewed, near-tree inputs.
    if (size >= 32768 && size <= uint64_t(n) * 2 && skew >= 64) {
      *result = {Ordering::vertices, true};
      return;
    }
    result->peel = false;
    if (skew < 1.05 || (local > samples / 2 && histogram[bins] < samples / 8))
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
      // Large nonresident inputs use individual vertex ranks.
      // Avoid sampling the densest inputs or strongly clustered rows.
      result->sample_rank = size >= 8ull * n && size < 256ull * n && local < samples / 8;
    }
  }
}

Traversal select_traversal(const PackedEdge* edges, Count size, Vertex n, bool resident) {
  if (n > size || size < 4096) return {Ordering::original};
  const Count samples = std::min(size, sample_limit);
  const Count bins = std::min(n, max_bins);
  Count* histogram;
  Traversal* result;
  device_alloc(&histogram, (bins + 2) * sizeof(Count));
  device_alloc(&result, sizeof(Traversal));
  cudaMemset(histogram, 0, (bins + 2) * sizeof(Count));
  sample_endpoints<<<blocks(samples, 256), 256>>>(edges, size, n, bins, samples, histogram);
  choose_order<<<1, 256>>>(histogram, bins, samples, n, resident, size, result);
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
  // Sampled slice ranks use one edge per 16.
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
// can only keep extra vertices. OR combines duplicates when building L.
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

// Assign high IDs to hubs so their masks are close together in L.
// Stable sorting preserves input ID order inside each bin.
// Relabeling whole slices leaves the five within-slice bits unchanged.
void orient_and_pack(const PackedEdge* input, PackedEdge* edges, Count size, Ordering ordering,
                     unsigned bits, Vertex n, bool sample_rank = false) {
  if (ordering == Ordering::original) {
    pack_lower<7><<<blocks(size, 256), 256>>>(input, edges, size, bits, nullptr, 0);
    return;
  }
  const unsigned shift = ordering == Ordering::slices ? 5 : 0;
  const Count stride = sample_rank ? (shift ? 16 : 8) : 1;
  Vertex* ids = rank_groups(input, size, shift, stride, n);
  pack_lower<7><<<blocks(size, 256), 256>>>(input, edges, size, bits, ids, shift);
  device_free(ids);
}

template <class Launch>
void measure_count(const Config& config, bool print_info, unsigned grid,
                   cudaEvent_t start, cudaEvent_t stop, Launch launch) {
  check_cuda(cudaEventRecord(stop));
  check_cuda(cudaEventSynchronize(stop));
  float prep_ms;
  check_cuda(cudaEventElapsedTime(&prep_ms, start, stop));

  TriangleCount* partials;
  device_alloc(&partials, partial_count * sizeof(TriangleCount));
  check_cuda(cudaMemset(partials, 0, partial_count * sizeof(TriangleCount)));
  check_cuda(cudaEventRecord(start));
  launch(dim3(32, warps_per_block), partials);
  check_cuda(cudaGetLastError());
  sum_partials<<<1, 256>>>(partials);
  check_cuda(cudaGetLastError());
  check_cuda(cudaEventRecord(stop));
  check_cuda(cudaEventSynchronize(stop));
  float kernel_ms;
  check_cuda(cudaEventElapsedTime(&kernel_ms, start, stop));
  check_cuda(cudaEventDestroy(start));
  check_cuda(cudaEventDestroy(stop));

  TriangleCount tc;
  check_cuda(cudaMemcpy(&tc, partials, sizeof(tc), cudaMemcpyDeviceToHost));
  device_free(partials);
  if (print_info) print_summary(config, grid, prep_ms, kernel_ms, tc);
}

// Sorting omits the low seven lane bits. Each run represents exactly
// one nonempty (128-vertex slice, row) pair, even with repeated edges.
struct BitmapStart {
  const PackedEdge* edges;
  __device__ bool operator()(Count p) const {
    return !p || (edges[p] >> 7) != (edges[p - 1] >> 7);
  }
};

__global__ void emit_bitmaps(const PackedEdge* edges, Count nnz, const Count* starts,
                             Count size, unsigned bits, GlobalIndex* keys, uint4* masks) {
  const Count p = thread_index();
  if (p >= size) return;
  const Count begin = starts[p], end = p + 1 == size ? nnz : starts[p + 1];
  const PackedEdge key = edges[begin] >> 7;
  keys[p] = ((key >> bits) << 32) | (key & ((PackedEdge{1} << bits) - 1));
  uint4 m = {};
  for (Count i = begin; i < end; ++i) {
    const unsigned lane = edges[i] & 127;
    const Mask bit = 1u << (31 - (lane & 31));
    switch (lane >> 5) {
      case 0: m.x |= bit; break;
      case 1: m.y |= bit; break;
      case 2: m.z |= bit; break;
      case 3: m.w |= bit; break;
    }
  }
  masks[p] = m;
}

// Indexed tiles compute masked L L^T. A and B intersect earlier
// neighbors of v and k, and L[k,v] selects the valid output entries.
void count_triangles(const std::vector<EdgeChunk>& chunks, const Config& config,
                     const PackedEdge* resident, bool print_info) {
  Count nnz = config.input_edges;
  if (!nnz) {
    if (print_info) print_summary(config, 0, 0, 0, 0);
    return;
  }
  Vertex n = config.padded_vertices();
  PackedEdge* edges = nullptr;
  if (!resident) {
    device_alloc(&edges, nnz * sizeof(PackedEdge));
    upload_edges(chunks, edges);
  }
  const PackedEdge* input = resident ? resident : edges;
  cudaEvent_t start, stop;
  check_cuda(cudaEventCreate(&start));
  check_cuda(cudaEventCreate(&stop));
  check_cuda(cudaEventRecord(start));

  auto [ordering, peel, sample_rank] = select_traversal(input, nnz, n, resident != nullptr);

  // Compact a private copy so warmup and timed calls see identical input.
  if (resident) device_alloc(&edges, nnz * sizeof(PackedEdge));
  if (peel && resident) {
    nnz = peel_edges(input, edges, nnz, n);
    if (!nnz) {
      device_free(edges);
      measure_count(config, print_info, 0, start, stop, [](dim3, TriangleCount*) {});
      return;
    }
    input = edges;
  }
  if (!resident) {
    if (n <= nnz && nnz >= 500000000) ordering = Ordering::vertices;
    else sample_rank = false;
  }

  // Group by (source slice q, destination v). OR reduction combines
  // duplicate and reversed edges regardless of the order of the lane bits.
  const unsigned bits = std::max(7, 32 - __builtin_clz(n - 1));
  if (resident && ordering == Ordering::original && bits <= 25 && nnz >= 32768 &&
      can_sort_by_slice(input, nnz)) {
    Count* starts = group_offsets(input, nnz, 32, n);
    order_lower<<<blocks(n, 128), sort_threads>>>(input, edges, starts, bits);
    device_free(starts);
  } else {
    orient_and_pack(input, edges, nnz, ordering, bits, n, sample_rank);
    EdgeScratch scratch;
    radix_sort(edges, nnz, 7, 2 * bits, scratch);
  }
  // Allocate four words per occupied (slice, row) pair.
  Count* starts;
  const Count size = select_tiles(BitmapStart{edges}, nnz, starts);
  GlobalIndex* keys;
  Mask* masks;
  device_alloc(&keys, size * sizeof(GlobalIndex));
  device_alloc(&masks, size * sizeof(uint4));
  emit_bitmaps<<<blocks(size, 256), 256>>>(edges, nnz, starts, size, bits, keys,
                                          reinterpret_cast<uint4*>(masks));
  device_free(starts);
  device_free(edges);

  // Index L once for both the B operand and the closing-edge mask.
  Vertex* rows;
  device_alloc(&rows, size * sizeof(Vertex));
  Count* offsets = lower_offsets<128>(keys, rows, size, n);
  uint2* directory;
  device_alloc(&directory, size * sizeof(uint2));
  check_cuda(cudaMemset(directory, 0, size * sizeof(uint2)));
  const bool ranked = ordering == Ordering::vertices;
  const auto build_index = ranked ? index_lower<true, 4> : index_lower<false, 4>;
  build_index<<<blocks(size, 256), 256>>>(masks, keys, offsets, directory, size, n);

  Count* tiles;
  const Count tile_count = select_tiles(TileStart{keys}, size, tiles);
  const unsigned grid = blocks(tile_count, warps_per_block);
  const auto count = ranked ? count_tiles<true, true, 4> : count_tiles<true, false, 4>;
  measure_count(config, print_info, grid, start, stop, [&](dim3 threads, TriangleCount* partials) {
    count<<<grid, threads>>>(tiles, tile_count, {keys, masks, rows, offsets},
                             {masks, rows, offsets, directory}, n, partials);
  });

  device_free(tiles);
  device_free(directory);
  device_free(offsets);
  device_free(rows);
  device_free(masks);
  device_free(keys);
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
  if (config.padded_vertices() <= nnz && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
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
