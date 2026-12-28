#include "../../common/strips.cuh"

#include <algorithm>
#include <cstring>

// Borrowed from Rust for one synchronous call. The first batch is COLS,
// followed by zero or more disjoint batches of later partition rows (IDXS).
struct Chunk {
  const PackedEdge* edges;
  size_t size;
};

struct Batch {
  const Chunk* chunks;
  size_t len;
  Count size;
};

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << "TriBIT partition failed: " << cudaGetErrorString(status) << '\n';
    std::exit(EXIT_FAILURE);
  }
}

// One worker owns one GPU. Copy the next batch on a nonblocking stream
// while the previous tile kernel is running on the default stream. Reuse
// bounded pinned storage instead of registering the whole WebGraph.
class Uploader {
  static constexpr size_t capacity = 1u << 19;
  cudaStream_t stream;
  PackedEdge* buffer[2];
  cudaEvent_t ready[2];

 public:
  Uploader() {
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
      check(cudaMallocHost(&buffer[i], capacity * sizeof(PackedEdge)));
      check(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
    }
  }

  ~Uploader() {
    for (int i = 0; i < 2; ++i) {
      cudaEventDestroy(ready[i]);
      cudaFreeHost(buffer[i]);
    }
    cudaStreamDestroy(stream);
  }

  PackedEdge* upload(const Batch& batch) {
    PackedEdge* input;
    device_alloc(&input, batch.size * sizeof(PackedEdge), stream);
    size_t written = 0, used = 0;
    int slot = 0;
    for (size_t i = 0; i < batch.len; ++i) {
      const auto [edges, size] = batch.chunks[i];
      for (size_t pos = 0; pos < size;) {
        if (!used) check(cudaEventSynchronize(ready[slot]));
        const size_t count = std::min(capacity - used, size - pos);
        std::memcpy(buffer[slot] + used, edges + pos, count * sizeof(PackedEdge));
        pos += count;
        used += count;
        if (used == capacity || written + used == batch.size) {
          check(cudaMemcpyAsync(input + written, buffer[slot], used * sizeof(PackedEdge),
                                cudaMemcpyHostToDevice, stream));
          check(cudaEventRecord(ready[slot], stream));
          written += used;
          used = 0;
          slot ^= 1;
        }
      }
    }
    check(cudaStreamSynchronize(stream));
    return input;
  }
};

// Both roles use the same global orientation. Sorting ignores the five
// lane bits because the OR reduction also collapses reciprocal arcs.
struct Lower {
  GlobalIndex* keys;
  Mask* masks;
  Vertex* rows;
  Count* offsets;
  Count size;
  Vertex n;
  Count* tiles = nullptr;
  Count tile_count = 0;

  Lower(const Batch& batch, Vertex vertices, Uploader& uploader) : n(vertices) {
    PackedEdge* edges = uploader.upload(batch);
    const unsigned bits = 32 - __builtin_clz(n - 1);
    pack_lower<<<blocks(batch.size, 256), 256>>>(edges, edges, batch.size, bits, nullptr, 0);
    EdgeScratch scratch;
    radix_sort(edges, batch.size, 5, 2 * bits, scratch);
    std::tie(keys, masks, size) = compress_lower(edges, batch.size, bits);
    device_free(edges);
    device_alloc(&rows, size * sizeof(Vertex));
    offsets = lower_offsets(keys, rows, size, n);
  }

  void select() {
    tile_count = select_tiles(TileStart{keys}, size, tiles);
  }

  void count(const Lower& b, dim3 threads, TriangleCount* partials) const {
    uint2* directory;
    device_alloc(&directory, b.size * sizeof(uint2));
    check(cudaMemsetAsync(directory, 0, b.size * sizeof(uint2)));
    index_lower<false><<<blocks(b.size, 256), 256>>>(b.masks, b.keys, b.offsets, directory, b.size, n);
    const auto kernel = this == &b ? count_tiles<true> : count_tiles<false>;
    kernel<<<blocks(tile_count, warps_per_block), threads>>>(
        tiles, tile_count, {keys, masks, rows, offsets},
        {b.masks, b.rows, b.offsets, directory}, n, partials);
    check(cudaGetLastError());
    device_free(directory);
  }

  ~Lower() {
    if (tiles) device_free(tiles);
    device_free(keys);
    device_free(masks);
    device_free(rows);
    device_free(offsets);
  }
  Lower(const Lower&) = delete;
  Lower& operator=(const Lower&) = delete;
};

struct Packed : DenseStrips<8> {
  Packed(const Batch& batch, Vertex n, Uploader& uploader)
      : Packed(uploader.upload(batch), batch.size, n) {}

 private:
  Packed(PackedEdge* input, Count size, Vertex n) : DenseStrips<8>(input, size, 0, n) {
    device_free(input);
  }
};

template <class Matrix>
void count_batches(const Batch* batches, size_t len, Vertex n, Uploader& uploader,
                   TriangleCount* partials) {
  const dim3 threads(32, warps_per_block);
  Matrix cols(batches[0], n, uploader);
  cols.select();
  // i < v < k. This column owns v. Either k is in the same partition
  // (diagonal), or exactly one later batch contains both i->k and v->k.
  cols.count(cols, threads, partials);
  for (size_t i = 1; i < len; ++i) {
    Matrix idxs(batches[i], n, uploader);
    cols.count(idxs, threads, partials);
  }
}
}  // namespace

extern "C" void init_worker(int gpu_id) {
  check(cudaSetDevice(gpu_id));
  configure_memory_pool(gpu_id);
}

extern "C" uint64_t count_column(const Batch* batches, size_t len, Vertex vertices) {
  thread_local Uploader uploader;
  const Vertex n = (vertices + 31) / 32 * 32;
  TriangleCount* partials;
  device_alloc(&partials, partial_count * sizeof(TriangleCount));
  check(cudaMemsetAsync(partials, 0, partial_count * sizeof(TriangleCount)));

  // Both roles must use the same representation. Bound the dense
  // footprint for every batch, including a potentially small tail.
  const bool dense = std::all_of(batches, batches + len, [n](const Batch& batch) {
    return dense_strips_fit(n, batch.size);
  });
  const auto launch = dense ? count_batches<Packed> : count_batches<Lower>;
  launch(batches, len, n, uploader, partials);
  check(cudaGetLastError());
  sum_partials<<<1, 256>>>(partials);
  TriangleCount result;
  check(cudaMemcpy(&result, partials, sizeof(result), cudaMemcpyDeviceToHost));
  device_free(partials);
  return result;
}
