#pragma once

#include "cuda.cuh"

// Pack [column group | row | lane] into 2*bits. The lower reduction
// combines lanes with OR, so their order and multiplicity do not matter.
template <unsigned lane_bits = 5>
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
  constexpr Vertex lanes = (1u << lane_bits) - 1;
  edges[idx] = (PackedEdge{c & ~lanes} << bits) | (PackedEdge{r} << lane_bits) | (c & lanes);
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

struct Or_Custom {
  template <typename T>
  __device__ __forceinline__ T operator()(const T& a, const T& b) const {
    return a | b;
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

auto compress_lower(const PackedEdge* edges, Count size, unsigned bits,
                    GlobalIndex* keys = nullptr, Mask* masks = nullptr) {
  return reduce_by_key(thrust::make_transform_iterator(edges, LowerKey{bits}),
                       thrust::make_transform_iterator(edges, LaneMask{}), size, Or_Custom{}, keys, masks);
}

template <unsigned width = 32>
Count* lower_offsets(const GlobalIndex* keys, Vertex* rows, Count size, Vertex n) {
  const Count groups = (n - 1) / width + 1;
  Count* offsets;
  device_alloc(&offsets, (groups + 1) * sizeof(Count));
  cudaMemset(offsets, 0, (groups + 1) * sizeof(Count));
  unpack_lower<<<blocks(size, 256), 256>>>(keys, rows, offsets + 1, size);
  fill_empty_groups(offsets + 1, groups);
  return offsets;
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

// A direct directory entry holds either a 32-bit mask or a one-based
// position in the wide mask array. Zero always denotes an absent row.
template <bool positions>
__device__ Mask directory_value(const Mask* masks, Count p) {
  if constexpr (positions) return p + 1;
  else return masks[p];
}

template <bool degree_ranked, bool positions = false>
__device__ void index_entry(const Mask* mask_l, uint2* directory, Count idx_l, Vertex j,
                            Vertex k, Count start, Count end, Vertex n) {
  if (degree_ranked && direct_column(j, end - start, n)) {
    reinterpret_cast<Mask*>(directory + start)[k - (j << 5)] = directory_value<positions>(mask_l, idx_l);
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

template <bool degree_ranked, unsigned words = 1>
__global__ void index_lower(const Mask* mask_l, const GlobalIndex* idxs_l, const Count* set_ptr_l,
                            uint2* directory, Count size, Vertex n) {
  const Count idx_l = thread_index();
  if (idx_l >= size) return;
  const GlobalIndex key = idxs_l[idx_l];
  const Vertex j = key >> 32;
  const Vertex k = static_cast<Vertex>(key);
  const Count start = set_ptr_l[j], end = set_ptr_l[j + 1];
  // Bucket ranges and presence bits stay in units of 32 vertices.
  index_entry<degree_ranked, (words > 1)>(mask_l, directory, idx_l, j * words, k, start, end, n);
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

template <bool positions = false>
__device__ Mask lookup_lower(Vertex k, Count start, Count end, const Vertex* rows_l, const Mask* mask_l) {
  if (start == end) return 0;
  // Narrow the sorted range, then verify the exact row even for a one-entry bucket.
  Count idx_l = start;
  for (Count span = end - start; span > 1; span = (span + 1) / 2) {
    const Count mid = idx_l + span / 2;
    if (mid < end && rows_l[mid] <= k) idx_l = mid;
  }
  return rows_l[idx_l] == k ? directory_value<positions>(mask_l, idx_l) : 0;
}

template <bool degree_ranked, bool positions = false>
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
        slice_l = directory_value<positions>(mask_l, hit.x - __popc(hit.y & (0u - bit)));
      } else {
        // Sparse bits can alias. Check the row and bound the linear walk.
        Count idx_l = hit.x - 1;
        while (idx_l > start && rows_l[idx_l] > k) {
          if (hit.x - idx_l == 16) {
            slice_l = lookup_lower<positions>(k, start, idx_l, rows_l, mask_l);
            break;
          }
          --idx_l;
        }
        if (rows_l[idx_l] == k) slice_l = directory_value<positions>(mask_l, idx_l);
      }
    }
  }
  return slice_l;
}
