#pragma once

#include "lower.cuh"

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

// A supplies the middle vertices v. The lookup side supplies both the
// candidates k and the closing edges. They alias for diagonal tasks.
struct TileInput {
  const GlobalIndex* keys;
  const Mask* masks;
  const Vertex* rows;
  const Count* offsets;
};

struct TileLookup {
  const Mask* masks;
  const Vertex* rows;
  const Count* offsets;
  const uint2* directory;
};

// For i < v < k, intersect c_{q,v} and c_{q,k} over i in slice q.
// Output (v,k) counts only when the bit for v in c_{j,k} confirms v -> k.
// The strict orientation in L then assigns each triangle to exactly one tile.
// The lookup must use the same bucket layout as index_lower.
template <bool diagonal, bool degree_ranked = false, unsigned words = 1>
__global__ void count_tiles(const Count* tiles, Count size, TileInput a, TileLookup b_index,
                            Vertex n, TriangleCount* tc_partials) {
  const auto [mask_l, rows_l, set_ptr_l, directory] = b_index;
  const Count tile = blockIdx.x * blockDim.y + threadIdx.y;
  if (tile >= size) return;
  const unsigned t = threadIdx.x;
  const Count first = tiles[tile];
  const GlobalIndex key = a.keys[first];
  static_assert(words == 1 || words == 4);
  const Vertex q = key >> 32, j = Vertex(key) / (32 * words);
  // A 16-ID group lies in exactly one 32-bit word of its gate.
  const unsigned gate_word = (Vertex(key) >> 5) % words;
  const Count end_q = set_ptr_l[q + 1], start = set_ptr_l[j], end = set_ptr_l[j + 1];
  // Off-diagonal k belongs to a later partition. Its offsets are
  // unrelated to positions in A, and the entire q list is eligible.
  const Count first_k = diagonal ? first + 1 : set_ptr_l[q];
  if (start == end || first_k >= end_q) return;
  const Count end_a = diagonal ? end_q : a.offsets[q + 1];
  // Lane quartet r holds rows r and r+8. Use the actual IDs for
  // membership tests because missing vertices have no entry in L.
  const Count p = first + t / 4;
  const Vertex v = p < end_a ? a.rows[p] : UINT32_MAX;
  const Vertex v2 = p + 8 < end_a ? a.rows[p + 8] : UINT32_MAX;
  const Vertex group = Vertex(key) >> 4;
  const Mask bit = 1u << (31 - (v & 31));
  const Mask bit2 = 1u << (31 - (v2 & 31));
  // Each quartet reads one row. The 128-bit format uses all four lanes.
  const unsigned word = t & 3;
  const Mask matA = (v >> 4) == group && word < words ? a.masks[size_t(p) * words + word] : 0;
  const Mask matA2 = (v2 >> 4) == group && word < words ? a.masks[size_t(p + 8) * words + word] : 0;
  const Mask relevant = __reduce_or_sync(0xffffffff, (matA ? bit : 0) | (matA2 ? bit2 : 0));
  // k must occur in both columns. Probe the longer one using the index.
  // In q, k must follow the first v. The gate enforces v < k in either direction.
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
      const Mask hit = indexed_lower<degree_ranked, (words > 1)>(
          k, lookup_j * words, lo, hi, rows_l, mask_l, directory, n);
      if constexpr (words == 1) {
        gate = scan_j ? mask_l[pos] : hit;
        col = scan_j ? hit : mask_l[pos];
        gate = col ? gate & relevant : 0;
      } else if (hit) {
        // Keep B as a one-based position until its group passes the gate.
        const Count g = scan_j ? pos : hit - 1;
        gate = mask_l[size_t(g) * words + gate_word] & relevant;
        if (gate) col = scan_j ? hit : pos + 1;
      }
    }
    const unsigned valid = __ballot_sync(0xffffffff, gate != 0);
    #pragma unroll
    for (unsigned offset = 0; offset < 32; offset += 8) {
      if (!(valid & (255u << offset))) continue;
      const Mask b = __shfl_sync(0xffffffff, col, offset + t / 4);
      Mask matB;
      if constexpr (words == 1) matB = word ? 0 : b;
      else matB = b ? mask_l[size_t(b - 1) * words + word] : 0;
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
