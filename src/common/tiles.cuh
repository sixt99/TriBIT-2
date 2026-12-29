#pragma once

#include "lower.cuh"

// Each run holds c_{q,v} for up to sixteen consecutive vertex IDs v in
// one 32-bit or two 8-bit gate slices. Keep the compressed positions, including any holes in v.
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

// A supplies the middle vertices v. The lookup side supplies both the
// candidates k and the closing edges. They alias for diagonal tasks.
template <class Bitmap>
struct TileInput {
  const GlobalIndex* keys;
  const Bitmap* masks;
  const Vertex* rows;
  const Count* offsets;
};

template <class Bitmap>
struct TileLookup {
  const Bitmap* masks;
  const Vertex* rows;
  const Count* offsets;
  const uint2* directory;
};

// For i < v < k, intersect c_{q,v} and c_{q,k} over i in slice q.
// Output (v,k) counts only when the bit for v in c_{j,k} confirms v -> k.
// The strict orientation in L then assigns each triangle to exactly one tile.
// The lookup must use the same bucket layout as index_lower.
template <bool diagonal, bool degree_ranked = false, class Bitmap = Mask>
__global__ void count_tiles(const Count* tiles, Count size, TileInput<Bitmap> a, TileLookup<Bitmap> b_index,
                            Vertex n, TriangleCount* tc_partials) {
  const auto [mask_l, rows_l, set_ptr_l, directory] = b_index;
  const Count tile = blockIdx.x * blockDim.y + threadIdx.y;
  if (tile >= size) return;
  const unsigned t = threadIdx.x;
  const Count first = tiles[tile];
  const GlobalIndex key = a.keys[first];
  constexpr bool bytes = sizeof(Bitmap) == 1;
  const Vertex q = key >> 32;
  // A covers an aligned 16-ID group, spanning at most two byte masks.
  const Vertex j = bytes ? (Vertex(key) >> 4) * 2 : Vertex(key) >> 5;
  const Count end_q = set_ptr_l[q + 1];
  // Off-diagonal k belongs to a later partition. Its offsets are
  // unrelated to positions in A, and the entire q list is eligible.
  const Count first_k = diagonal ? first + 1 : set_ptr_l[q];
  if (first_k >= end_q) return;
  const Count end_a = diagonal ? end_q : a.offsets[q + 1];
  // Lane quartet r holds rows r and r+8. Use the actual IDs for
  // membership tests because missing vertices have no entry in L.
  const Count p = first + t / 4;
  const Vertex v = p < end_a ? a.rows[p] : UINT32_MAX;
  const Vertex v2 = p + 8 < end_a ? a.rows[p + 8] : UINT32_MAX;
  const Vertex group = Vertex(key) >> 4;
  constexpr unsigned gate_last = bytes ? 15 : 31;
  const Mask bit = 1u << (gate_last - (v & gate_last));
  const Mask bit2 = 1u << (gate_last - (v2 & gate_last));
  // One bitmap per dot product, zero-extended into the first MMA word.
  const Mask matA = (v >> 4) == group && !(t & 3) ? a.masks[p] : 0;
  const Mask matA2 = (v2 >> 4) == group && !(t & 3) ? a.masks[p + 8] : 0;
  const Mask relevant = __reduce_or_sync(0xffffffff, (matA ? bit : 0) | (matA2 ? bit2 : 0));
  // k must occur in both columns. Probe the longer one using the index.
  // In q, k must follow the first v. The gate enforces v < k in either direction.
  const Count middle = set_ptr_l[j + 1];
  const Count start = bytes && !(relevant & 0xff00u) ? middle : set_ptr_l[j];
  const Count end = bytes && (relevant & 0xffu) ? set_ptr_l[j + 2] : middle;
  if (start == end) return;
  const bool scan_j = end - start < end_q - first_k;
  const Count begin = scan_j ? start : first_k;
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
      if constexpr (bytes) {
        if (scan_j) {
          // A repeated k across slices contributes disjoint gate bits.
          gate = (Mask(mask_l[pos]) << (pos < middle ? 8 : 0)) & relevant;
          if (gate) col = indexed_lower<degree_ranked>(k, q / 4, lo, hi, rows_l, mask_l, directory, n);
        } else {
          // Assemble the matching 16-bit gate for this B column.
          if (start < middle)
            gate = indexed_lower<degree_ranked>(k, j / 4, start, middle, rows_l, mask_l, directory, n) << 8;
          if (middle < end)
            gate |= indexed_lower<degree_ranked>(k, (j + 1) / 4, middle, end, rows_l, mask_l, directory, n);
          col = mask_l[pos];
        }
      } else {
        const Mask hit = indexed_lower<degree_ranked>(k, lookup_j, lo, hi, rows_l, mask_l, directory, n);
        gate = scan_j ? mask_l[pos] : hit;
        col = scan_j ? hit : mask_l[pos];
      }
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
