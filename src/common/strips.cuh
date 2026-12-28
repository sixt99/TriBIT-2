#pragma once

#include "tiles.cuh"

#include <algorithm>

// The global sort restores [source | destination] before sorting (bits=0
// for its consumers). The segmented sort leaves the lower keys packed.
__device__ PackedEdge unpack_edge(PackedEdge key, unsigned bits) {
  if (!bits) return key;
  const Vertex c = ((key >> bits) & ~31u) | (key & 31);
  const Vertex r = (key >> 5) & ((PackedEdge{1} << bits) - 1);
  return (PackedEdge{c} << 32) | r;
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
__global__ void fill_strips(const PackedEdge* edges, Count size, unsigned bits, Mask* mat, Vertex n, Vertex upper_last) {
  const Count p = thread_index();
  if (p >= size) return;
  const PackedEdge edge = unpack_edge(edges[p], bits);
  // Ranked edges have already been oriented by the packer.
  const auto [i, k] = upper_last ? upper_coordinates(edge >> 32, Vertex(edge), upper_last)
                                 : uint2{Vertex(edge >> 32), Vertex(edge)};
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
__global__ void count_strips(const Mask* mat_a, const Mask* mat, Vertex n, const Mask* qbits, const Mask* vbits,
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
  const Mask* a = mat_a + strip_offset<words>(q, n) + v * words + offset;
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

// Budget about 18 bytes per record for the triangular array. Bound
// word offsets and the per-warp 32-bit subtotal even on complete graphs.
inline bool dense_strips_fit(Vertex n, Count size) {
  const uint64_t padded = (uint64_t(n) + 255) / 256 * 256;
  return padded <= 262144 && padded * padded <= 288ull * size;
}

template <unsigned words>
struct DenseStrips {
  Vertex n;
  Mask *mat, *qbits, *vbits;
  Count* tiles = nullptr;
  Count size = 0;
  unsigned split = 0;

  DenseStrips(const PackedEdge* input, Count nnz, unsigned bits, Vertex vertices, Vertex upper_last = 0)
      : n((vertices + 255) / 256 * 256) {
    const Count groups = n / (32 * words);
    const size_t length = size_t(groups) * (groups + 1) / 2 * 32 * words * words;
    device_alloc(&mat, length * sizeof(Mask));
    cudaMemset(mat, 0, length * sizeof(Mask));
    const size_t index_bytes = size_t(groups) * (n / 256) * sizeof(Mask);
    device_alloc(&qbits, index_bytes);
    cudaMemset(qbits, 0, index_bytes);
    device_alloc(&vbits, size_t(n / 32) * (n / 256) * sizeof(Mask));
    fill_strips<words><<<blocks(nnz, 256), 256>>>(input, nnz, bits, mat, n, upper_last);
    index_strips<words><<<dim3(n / 256, groups), words * 32>>>(mat, n, qbits, vbits);
  }

  // Only the middle partition needs a work list. Later partitions supply
  // B and the closing-edge bitmap at the same global coordinates.
  void select() {
    const Count total = (n / (32 * words)) * (n / 32);
    size = select_tiles(NonemptyTile{qbits}, total, tiles);
    split = std::min(n / 256, size < total / 4 ? 16u : 8u);
  }

  unsigned grid() const { return blocks(size, warps_per_block) * split; }

  void count(const DenseStrips& other, dim3 threads, TriangleCount* partials) const {
    count_strips<words><<<grid(), threads>>>(
        mat, other.mat, n, other.qbits, other.vbits, tiles, size, split, partials);
  }

  ~DenseStrips() {
    if (tiles) device_free(tiles);
    device_free(vbits);
    device_free(qbits);
    device_free(mat);
  }
  DenseStrips(const DenseStrips&) = delete;
  DenseStrips& operator=(const DenseStrips&) = delete;
};
