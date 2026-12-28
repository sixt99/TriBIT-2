#include <cuda_profiler_api.h>
#include "../common/tiles.cuh"
#include <cub/version.cuh>
#include <cuda/std/tuple>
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

// Masked L L^T. For i < v < k, the warp intersects L[v,:] and L[k,:]
// over a 32-source slice and keeps the result only when L[k,v] is set.
void count_triangles(const std::vector<EdgeChunk>& chunks, const Config& config,
                     const PackedEdge* resident, bool print_info) {
  const Count nnz = config.input_edges;
  if (!nnz) {
    if (print_info) print_summary(config, 0, 0, 0, 0);
    return;
  }
  const Vertex n = (config.input_vertices + 31u) & ~31u;
  const unsigned bits = 32 - __builtin_clz(n - 1);
  PackedEdge* edges;
  device_alloc(&edges, nnz * sizeof(PackedEdge));
  if (!resident) upload_edges(chunks, edges);

  cudaEvent_t start, stop;
  check_cuda(cudaEventCreate(&start));
  check_cuda(cudaEventCreate(&stop));
  check_cuda(cudaEventRecord(start));

  // Group by (source slice q, destination v). OR reduction combines the
  // five low source bits into a bitmap and collapses duplicate edges.
  pack_lower<<<blocks(nnz, 256), 256>>>(resident ? resident : edges, edges, nnz, bits, nullptr, 0);
  EdgeScratch scratch;
  radix_sort(edges, nnz, 5, 2 * bits, scratch);
  auto [keys, masks, size] = compress_lower(edges, nnz, bits);
  device_free(edges);

  // Index L once for both the B operand and the closing-edge mask.
  Vertex* rows;
  device_alloc(&rows, size * sizeof(Vertex));
  Count* offsets = lower_offsets(keys, rows, size, n);
  uint2* directory;
  device_alloc(&directory, size * sizeof(uint2));
  check_cuda(cudaMemset(directory, 0, size * sizeof(uint2)));
  index_lower<false><<<blocks(size, 256), 256>>>(masks, keys, offsets, directory, size, n);

  // One warp per nonempty A tile of up to 16 aligned destination IDs.
  Count* tiles;
  const Count tile_count = select_tiles(TileStart{keys}, size, tiles);
  const unsigned grid = blocks(tile_count, warps_per_block);
  check_cuda(cudaEventRecord(stop));
  check_cuda(cudaEventSynchronize(stop));
  float prep_ms;
  check_cuda(cudaEventElapsedTime(&prep_ms, start, stop));

  TriangleCount* partials;
  device_alloc(&partials, partial_count * sizeof(TriangleCount));
  check_cuda(cudaMemset(partials, 0, partial_count * sizeof(TriangleCount)));
  check_cuda(cudaEventRecord(start));
  count_tiles<true><<<grid, dim3(32, warps_per_block)>>>(
      tiles, tile_count, {keys, masks, rows, offsets}, {masks, rows, offsets, directory}, n, partials);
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
  device_free(tiles);
  device_free(directory);
  device_free(offsets);
  device_free(rows);
  device_free(masks);
  device_free(keys);
  check_cuda(cudaDeviceSynchronize());
  if (print_info) print_summary(config, grid, prep_ms, kernel_ms, tc);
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
  if (config.input_vertices <= nnz && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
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
