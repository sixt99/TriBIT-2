#include <cuda_profiler_api.h>
#include "../common/strips.cuh"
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

__global__ void group_ends(const PackedEdge* edges, Count size, Count* ends) {
  const Count i = thread_index();
  if (i >= size) return;
  const Vertex group = Vertex(edges[i]) >> 5;
  if (i + 1 == size || Vertex(edges[i + 1]) >> 5 != group) ends[group] = i + 1;
}

constexpr unsigned sort_threads = 128;
constexpr unsigned keys_per_thread = 8;
constexpr Count group_capacity = sort_threads * keys_per_thread;

// The block sort needs nondecreasing logical U column groups and
// bounded groups. A sorted group overflows if two entries group_capacity
// apart share the high 27 column bits. Duplicate lanes merge by OR.
__global__ void detect_violation(const PackedEdge* edges, Count size, Count* flag) {
  for (Count base = blockIdx.x * blockDim.x; base < size - 1; base += gridDim.x * blockDim.x) {
    const Count i = base + threadIdx.x;
    bool bad = false;
    if (i + 1 < size) {
      const Vertex group = Vertex(edges[i]) >> 5;
      bad = group > (Vertex(edges[i + 1]) >> 5);
      if (i + group_capacity < size)
        bad |= group == (Vertex(edges[i + group_capacity]) >> 5);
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
__global__ void order_upper(const PackedEdge* edges, PackedEdge* packed, const Count* offsets, unsigned bits) {
  using Sort = cub::BlockRadixSort<unsigned, sort_threads, keys_per_thread>;
  __shared__ typename Sort::TempStorage storage;
  const Count col = blockIdx.x;
  const Count first = offsets[col], size = offsets[col + 1] - first;
  if (!size) return;

  // Mirror the sorted group ranges as well as both vertex IDs.
  const Count output = offsets[gridDim.x] - offsets[col + 1];
  const Vertex last = gridDim.x * 32 - 1;
  // Padding can tie a real maximum key. It must match all its bits even
  // outside the radix range so either one produces the same packed edge.
  const unsigned pad = (PackedEdge{1} << (bits + 5)) - 1;
  unsigned keys[keys_per_thread];
  #pragma unroll
  for (unsigned j = 0; j < keys_per_thread; ++j) {
    const unsigned i = threadIdx.x + sort_threads * j;
    const PackedEdge edge = i < size ? edges[first + i] : 0;
    const auto [c, r] = upper_coordinates(edge >> 32, Vertex(edge), last);
    keys[j] = i < size ? (r << 5) | (c & 31) : pad;
  }
  Sort(storage).SortBlockedToStriped(keys, 0, bits + 5);
  #pragma unroll
  for (unsigned j = 0; j < keys_per_thread; ++j) {
    const unsigned i = threadIdx.x + sort_threads * j;
    if (i < size) packed[output + i] = (PackedEdge{gridDim.x - 1 - col} << (bits + 5)) | keys[j];
  }
}

Count* group_offsets(const PackedEdge* edges, Count size, Vertex n) {
  const Count groups = n / 32;
  Count* offsets;
  device_alloc(&offsets, (groups + 1) * sizeof(Count));
  cudaMemset(offsets, 0, (groups + 1) * sizeof(Count));
  group_ends<<<blocks(size, 256), 256>>>(edges, size, offsets + 1);
  fill_empty_groups(offsets + 1, groups);
  return offsets;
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
      // Large nonresident inputs use individual vertex ranks.
      // Avoid sampling the densest inputs or strongly clustered rows.
      result->sample_rank = size >= 8ull * n && size < 256ull * n && local < samples / 8;
    }
  }
}

Traversal select_traversal(const PackedEdge* edges, Count size, Vertex n, bool resident) {
  if (n > size || size < 4096) return {Ordering::original, 0};
  const Count samples = std::min(size, sample_limit);
  const Count bins = std::min(n, max_bins);
  Count* histogram;
  const bool allow_strips = resident && dense_strips_fit(n, size);
  Traversal* result;
  device_alloc(&histogram, (bins + 2) * sizeof(Count));
  device_alloc(&result, sizeof(Traversal));
  cudaMemset(histogram, 0, (bins + 2) * sizeof(Count));
  sample_endpoints<<<blocks(samples, 256), 256>>>(edges, size, n, bins, samples, histogram);
  choose_order<<<1, 256>>>(histogram, bins, samples, n, resident, allow_strips, size, result);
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
// can only keep extra vertices. OR combines duplicates when building U.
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

// Assign high IDs to hubs so their masks are close together in U.
// Stable sorting preserves input ID order inside each bin.
// Relabeling whole slices leaves the five within-slice bits unchanged.
void orient_and_pack(const PackedEdge* input, PackedEdge* edges, Count size, Ordering ordering,
                     unsigned bits, Vertex n, bool sample_rank = false) {
  if (ordering == Ordering::original) {
    pack_lower<<<blocks(size, 256), 256>>>(input, edges, size, bits, nullptr, 0, n - 1);
    return;
  }
  const unsigned shift = ordering == Ordering::slices ? 5 : 0;
  const Count stride = sample_rank ? (shift ? 16 : 8) : 1;
  Vertex* ids = rank_groups(input, size, shift, stride, n);
  pack_lower<<<blocks(size, 256), 256>>>(input, edges, size, bits, ids, shift, n - 1);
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

template <unsigned words>
void count_packed(const PackedEdge* input, Count nnz, unsigned bits, const Config& config,
                  bool print_info, cudaEvent_t start, cudaEvent_t stop) {
  const Vertex n = config.padded_vertices();
  DenseStrips<words> mat(input, nnz, bits, n, bits ? 0 : n - 1);
  mat.select();
  measure_count(config, print_info, mat.grid(), start, stop, [&](dim3 threads, TriangleCount* partials) {
    mat.count(mat, threads, partials);
  });
}

// One slot stores a 128 x 16 tile of mirrored U, including both 8-column B halves.
// The slot is shared by all three roles (A, B and closing-edge bitmap).
// The key is (source strip, destination tile). A real key never uses bit 63.
using TileKey = unsigned long long;
constexpr TileKey empty_tile = ~TileKey{0};
constexpr unsigned max_probes = 96;
constexpr unsigned tile_words = 16 * 4;

struct TileStorage {
  Vertex last;  // Last ID after padding to a full 128-vertex strip.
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

__device__ uint2 strip_endpoints(PackedEdge edge, const Vertex* rank, Vertex last) {
  const Vertex a = edge >> 32, b = Vertex(edge);
  const Vertex x = rank[a >> 7] * 128 + (a & 127);
  const Vertex y = rank[b >> 7] * 128 + (b & 127);
  return upper_coordinates(min(x, y), max(x, y), last);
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
  const auto [i, k] = strip_endpoints(edge, rank, strips.last);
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
  const auto [i, k] = strip_endpoints(edges[p], rank, strips.last);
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
  strips.last = groups * 128u - 1;
  strips.stride = stride;
  const Count words = groups * stride;
  device_alloc(&strips.occupied, words * sizeof(Mask));
  cudaMemset(strips.occupied, 0, words * sizeof(Mask));
  device_alloc(&strips.offsets, (words + 1) * sizeof(Count));
  cudaMemset(strips.offsets, 0, sizeof(Count));
  Vertex* rank = rank_groups(input, nnz, 7, 128, config.padded_vertices());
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
  const Count groups = (config.padded_vertices() - 1) / 128 + 1;
  const Count stride = (groups + 3) / 4;
  // Budget one pair of occupancy and offset words per three input edges.
  // Unlike the hash table, the bitmap reveals the exact number of
  // occupied tiles before allocation. Allow up to 276 / 16 bytes per
  // input record for masks, flags and descriptors on resident graphs.
  if (uint64_t(groups) * stride <= nnz / 3)
    return try_bitmap_strips(input, nnz, resident ? nnz / 16 : capacity, groups, stride,
                             config, print_info, start, stop);

  SparseStrips strips{};
  strips.last = groups * 128u - 1;
  strips.capacity = capacity;
  device_alloc(&strips.keys, capacity * sizeof(TileKey));
  cudaMemset(strips.keys, 0xff, capacity * sizeof(TileKey));
  strips.allocate(capacity);

  Count *counts, *ends;
  device_alloc(&counts, (groups + 2) * sizeof(Count));
  cudaMemset(counts, 0, (groups + 2) * sizeof(Count));
  // Sample one edge per 128 entries to rank 128-vertex strips.
  Vertex* rank = rank_groups(input, nnz, 7, 128, config.padded_vertices());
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

// All layouts compute (U U^T) masked by U in the selected vertex order.
// For i < v < k, intersect rows i and v at k and require U[i,v].
// Mirroring after ranking maps (k,v,i) to increasing physical IDs, so
// the shared lower-layout kernels see the same gate and count each trio once.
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

  // Dense strips pack 128 or 256 source bits. Sparse strips pack 128
  // and fall through to indexed tiles if their storage budget is exceeded.
  auto [ordering, words, peel, capacity, sample_rank] =
      select_traversal(input, nnz, n, resident != nullptr);
  if (capacity && try_sparse_strips(input, nnz, capacity, resident != nullptr, config,
                                    print_info, start, stop)) {
    if (edges) device_free(edges);
    return;
  }
  if (words) {
    const bool ranked = ordering == Ordering::vertices;
    const unsigned bits = 32 - __builtin_clz(n - 1);
    if (ranked) {
      device_alloc(&edges, nnz * sizeof(PackedEdge));
      orient_and_pack(input, edges, nnz, ordering, bits, n);
    }
    const auto count = words == 4 ? count_packed<4> : count_packed<8>;
    count(ranked ? edges : input, nnz, ranked ? bits : 0, config, print_info, start, stop);
    if (ranked) device_free(edges);
    return;
  }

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

  // Group by mirrored U column slice and row. OR reduction combines
  // duplicate and reversed edges regardless of the order of the lane bits.
  const unsigned bits = 32 - __builtin_clz(n - 1);
  if (resident && ordering == Ordering::original && bits <= 27 && nnz >= 32768 &&
      can_sort_by_slice(input, nnz)) {
    Count* starts = group_offsets(input, nnz, n);
    order_upper<<<n / 32, sort_threads>>>(input, edges, starts, bits);
    device_free(starts);
  } else {
    orient_and_pack(input, edges, nnz, ordering, bits, n, sample_rank);
    EdgeScratch scratch;
    radix_sort(edges, nnz, 5, 2 * bits, scratch);
  }
  auto [keys, masks, size] = compress_lower(edges, nnz, bits);
  device_free(edges);

  // Index L once for both the B operand and the closing-edge mask.
  Vertex* rows;
  device_alloc(&rows, size * sizeof(Vertex));
  Count* offsets = lower_offsets(keys, rows, size, n);
  uint2* directory;
  device_alloc(&directory, size * sizeof(uint2));
  check_cuda(cudaMemset(directory, 0, size * sizeof(uint2)));
  const bool ranked = ordering == Ordering::vertices;
  const auto build_index = ranked ? index_lower<true> : index_lower<false>;
  build_index<<<blocks(size, 256), 256>>>(masks, keys, offsets, directory, size, n);

  Count* tiles;
  const Count tile_count = select_tiles(TileStart{keys}, size, tiles);
  const unsigned grid = blocks(tile_count, warps_per_block);
  const auto count = ranked ? count_tiles<true, true> : count_tiles<true, false>;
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
