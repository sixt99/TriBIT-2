#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/version.cuh>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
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
using WarpCount = uint64_t;
using TriangleCount = unsigned long long;  // CUDA atomicAdd overload
static_assert(sizeof(TriangleCount) == 8);

constexpr Vertex max_dimension = UINT32_MAX - UINT32_MAX % 32;
constexpr Count max_edges = INT_MAX;

Vertex N;
__constant__ Vertex d_N;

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
void exclusive_sum(in_T vector, out_T output, Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, vector, output, size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, vector, output, size);
  device_free(d_temp_storage);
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

template <typename T>
__global__ void finalize_sum(T* output, T* last, Count size) {
  if (threadIdx.x == 0 && blockIdx.x == 0) output[size] = output[size - 1] + last[0];
}

// Output will be "0,inclusive_sum", so output should have size+1
// Safe for in-place operations
template <typename in_T, typename out_T>
// vector can be an ITERATOR or a pointer. output will always be a pointer
void complete_sum(in_T vector, out_T* output, Count size) {
  out_T* d_last;
  device_alloc(&d_last, sizeof(out_T));
  thrust::copy_n(thrust::device, vector + size - 1, 1, d_last);  // Works for pointer and also iterator
  exclusive_sum(vector, output, size);
  finalize_sum<<<1, 1>>>(output, d_last, size);
  device_free(d_last);
}

template <typename in_T, typename out_T, typename mask_T>
Count device_select_flagged(in_T d_in, out_T d_out, mask_T d_mask, Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  Count* d_num_selected = nullptr;
  device_alloc(&d_num_selected, sizeof(Count));

  cudaError_t cuda_status =
      cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes, d_in, d_mask, d_out, d_num_selected, size);
  if (cuda_status != cudaSuccess) {
    std::cerr << "error: " << cudaGetErrorString(cuda_status) << std::endl;
    exit(1);
  }
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cuda_status =
      cub::DeviceSelect::Flagged(d_temp_storage, temp_storage_bytes, d_in, d_mask, d_out, d_num_selected, size);
  if (cuda_status != cudaSuccess) {
    std::cerr << "error: " << cudaGetErrorString(cuda_status) << std::endl;
    exit(1);
  }
  Count h_count;
  cudaMemcpy(&h_count, d_num_selected, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(d_temp_storage);
  device_free(d_num_selected);
  return h_count;
}

template <typename T>
struct NullableType {
  T value = T(0);
  bool is_null = false;
};

template <typename A, typename B, typename C>
__device__ NullableType<A> binary_search(A idx_start,
                                         A idx_end,  // exclusive
                                         B* values, C target) {
  NullableType<A> result;
  while (idx_start < idx_end) {
    A middle_point = idx_start + (idx_end - idx_start) / 2;
    if (values[middle_point] < target)
      idx_start = middle_point + 1;
    else if (target < values[middle_point])
      idx_end = middle_point;
    else {
      result.value = middle_point;
      return result;
    }
  }
  result.is_null = true;
  return result;
}

template <typename A, typename B, typename C>
__device__ A binary_search_bounds(A idx_start,
                                  A idx_end,  // exclusive (just pass len(values) in many cases)
                                  B* values, C target) {
  while (idx_start < idx_end) {
    A middle_point = idx_start + (idx_end - idx_start) / 2;
    if (values[middle_point] <= target)
      idx_start = middle_point + 1;
    else
      idx_end = middle_point;
  }
  return idx_start - 1;
}

// Parse wide before narrowing so neither padding nor 1-based IDs can wrap.
void read_mtx(const std::string& input_file, std::vector<PackedEdge>& edges) {
  std::ifstream file(input_file);
  if (!file) throw std::runtime_error("cannot open " + input_file);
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

  // The header can include self-loops, which do not enter DeviceSelect.
  if (entries <= max_edges) edges.reserve(entries);
  uint64_t seen = 0;
  while (std::getline(file, line)) {
    const char* pos = line.data();
    const char* end = pos + line.size();
    auto skip_space = [&]() {
      while (pos != end && (*pos == ' ' || *pos == '\t' || *pos == '\r')) ++pos;
    };
    skip_space();
    if (pos == end || *pos == '%') continue;
    auto read_vertex = [&]() -> Vertex {
      uint64_t id;
      auto [next, error] = std::from_chars(pos, end, id);
      if (error != std::errc{} || id == 0 || id > rows ||
          (next != end && *next != ' ' && *next != '\t' && *next != '\r'))
        throw std::runtime_error("invalid vertex ID at entry " + std::to_string(seen + 1));
      pos = next;
      skip_space();
      return static_cast<Vertex>(id - 1);
    };
    Vertex r = read_vertex();
    Vertex c = read_vertex();  // Ignore any weight columns.
    ++seen;
    if (r == c) continue;
    if (edges.size() == max_edges)
      throw std::runtime_error("too many non-loop entries for CUB DeviceSelect (maximum " +
                               std::to_string(max_edges) + ")");
    if (r < c) std::swap(r, c);
    edges.push_back((PackedEdge{c} << 32) | r);
  }
  if (seen != entries) throw std::runtime_error("entry count differs from Matrix Market header");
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

__global__ void find_global_idxs(const PackedEdge* d_cols_rows_zipped, GlobalIndex* global_idxs, const Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    const Vertex c = static_cast<Vertex>(d_cols_rows_zipped[idx] >> 32);
    const Vertex r = static_cast<Vertex>(d_cols_rows_zipped[idx]);
    global_idxs[idx] = r + GlobalIndex{c / 32} * d_N;
  }
}

__global__ void find_global_idxs_u(const PackedEdge* d_cols_rows_zipped, GlobalIndex* global_idxs, const Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    const Vertex c = static_cast<Vertex>(d_cols_rows_zipped[idx] >> 32);
    const Vertex r = static_cast<Vertex>(d_cols_rows_zipped[idx]);
    global_idxs[idx] = GlobalIndex{c} * (d_N / 32) + r / 32;
  }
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

template <typename T>
__host__ void radix_sort(T*& input, const Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  T* output;
  device_alloc(&output, size * sizeof(T));

  cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, input, output, size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, input, output, size);

  device_free(input);
  device_free(d_temp_storage);

  input = output;
}

template <typename keyt, typename valuet>
__host__ void radix_sort_pairs(keyt*& global_idxs, valuet*& d_cols, const Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;

  keyt* global_idxs_out;
  valuet* d_cols_out;
  device_alloc(&global_idxs_out, size * sizeof(keyt));
  device_alloc(&d_cols_out, size * sizeof(valuet));

  cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, global_idxs, global_idxs_out, d_cols, d_cols_out,
                                  size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, global_idxs, global_idxs_out, d_cols, d_cols_out,
                                  size);

  device_free(global_idxs);
  device_free(d_cols);
  device_free(d_temp_storage);

  global_idxs = global_idxs_out;
  d_cols = d_cols_out;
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

template <typename ReductionOpt>
__host__ Count compress_mask(GlobalIndex*& global_idxs, Mask*& d_mask_l, const Count size,
                                ReductionOpt reduction_op) {
  auto [global_idxs_out, d_mask_lout, num_runs_out] = reduce_by_key(global_idxs, d_mask_l, size, reduction_op);

  device_free(global_idxs);
  device_free(d_mask_l);
  d_mask_l = d_mask_lout;
  global_idxs = global_idxs_out;

  return num_runs_out;
}

template <typename T>
__global__ void compute_histogram_l(const T* d_input, Count* d_hist, Count size) {
  const Count idx = thread_index();
  if (idx < size) atomicAdd(&d_hist[d_input[idx] / d_N], 1);
}

struct divide_by_N_32 {
  __device__ Vertex operator()(GlobalIndex x) const {
    return static_cast<Vertex>(x / (d_N / 32));
  }
};

template <typename inT, typename outT>
__global__ void modulo_N(const inT* in, outT* out, const Count size) {
  const Count idx = thread_index();
  if (idx < size) out[idx] = static_cast<outT>(in[idx] % d_N);
}

template <typename inT, typename outT>
__global__ void modulo_N_32(const inT* in, outT* out, const Count size) {
  const Count idx = thread_index();
  if (idx < size) out[idx] = static_cast<outT>(in[idx] % (d_N / 32));
}

__global__ void get_rows(const PackedEdge* d_cols_rows_zipped, Vertex* d_out, Count size) {
  const Count idx = thread_index();
  if (idx < size) d_out[idx] = static_cast<Vertex>(d_cols_rows_zipped[idx]);
}

__inline__ __device__ uint32_t warpSum32(uint32_t val) {
  // full warp reduction
  for (int offset = 16; offset > 0; offset /= 2) val += __shfl_down_sync(0xffffffff, val, offset);
  return val;  // thread 0 has total sum
}

__global__ void compute_binary_popcount_mma_9(
    const Mask* d_mask_u, const Vertex* d_col_id_u, const Mask* d_mask_l, const Vertex* d_col_id_l,
    const Count* d_set_ptr_l, const Vertex* d_idxs, TriangleCount* d_result, const Count* popc_array,
    Count compressed_size_u, const WarpCount* d_n_blocks_per_row, WarpCount total_num_warps,
    const Count* d_i_values) {
  const WarpCount real_idx = 4 * WarpCount{blockIdx.x} + threadIdx.y;
  WarpCount idx;
  if (real_idx >= total_num_warps)
    idx = total_num_warps - 1;
  else
    idx = real_idx;

  Count row = binary_search_bounds(0u, compressed_size_u, d_n_blocks_per_row, idx);
  Count i = d_i_values[row];
  WarpCount block_dim_x = (popc_array[i + 1] - popc_array[i] + 31ULL) / 32;
  WarpCount block_x = block_dim_x - (d_n_blocks_per_row[row + 1] - idx);

  __align__(16) __shared__ Mask dA[32];
  __align__(16) __shared__ Mask dB[4 * 32];
  __align__(16) __shared__ int32_t dD[4 * 64];

  // Fill dA
  const Count col = row;
  if (threadIdx.x < 8 && threadIdx.y < 4)
    dA[4 * threadIdx.x + threadIdx.y] = (threadIdx.x == 0 && real_idx == idx) ? d_mask_u[col] : 0;

  // Fill dB
  if (threadIdx.x < 32 && threadIdx.y < 4) {
    Count padding = ((32 - ((popc_array[i + 1] - popc_array[i]) & 31)) & 31);
    const uint64_t idxx = popc_array[i] + 32 * block_x + threadIdx.x - padding;
    const unsigned int unrolled_id = 32 * (threadIdx.x / 8) + 4 * (threadIdx.x % 8) + threadIdx.y;
    if (popc_array[i] <= idxx && idxx < popc_array[i + 1] && real_idx == idx) {
      const Vertex id = d_idxs[idxx];
      const Vertex c = d_col_id_u[col];
      NullableType<Count> result = binary_search(d_set_ptr_l[c], d_set_ptr_l[c + 1], d_col_id_l, id);
      dB[unrolled_id] = !result.is_null ? d_mask_l[result.value] : 0;
    } else
      dB[unrolled_id] = 0;
    __syncthreads();
  }

  asm volatile(
      R"(
                        // Execute tensor core
                        .reg .b32 a, b, c<2>, d<2>;
                        mov.b32 c0, 0;
                        mov.b32 c1, 0;
                        wmma.load.a.sync.aligned.m8n8k128.shared.row.b1 {a}, [%0];
                        wmma.load.b.sync.aligned.m8n8k128.shared.col.b1 {b}, [%1];
                        wmma.mma.and.popc.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32 {d0,d1}, {a}, {b}, {c0,c1};

                        // Store to dD
                        wmma.store.d.sync.aligned.m8n8k128.shared.row.s32 [%2], {d0,d1};
        )"
      :
      : "l"(dA), "l"(dB + 32 * threadIdx.y), "l"(dD + 64 * threadIdx.y)
      : "memory");
  __syncthreads();

  if (threadIdx.y == 0) {
    uint32_t val = dD[threadIdx.x % 8 + (threadIdx.x / 8) * 64];
    val = warpSum32(val);
    if (threadIdx.x == 0) {
      atomicAdd(d_result, static_cast<TriangleCount>(val));
    }
  }
}

__global__ void create_non_compact_mask_l(const PackedEdge* d_cols_rows_zipped, Mask* d_mask_l, const Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    Vertex c = static_cast<Vertex>(d_cols_rows_zipped[idx] >> 32);
    d_mask_l[idx] = Mask{1} << (31 - c % 32);
  }
}

__global__ void create_non_compact_mask_u(const PackedEdge* d_cols_rows_zipped, Mask* d_mask_u, const Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    Vertex r = static_cast<Vertex>(d_cols_rows_zipped[idx]);
    d_mask_u[idx] = Mask{1} << (31 - r % 32);
  }
}

template <typename out_T>
__global__ void flag_non_singletons(const PackedEdge* d_in, out_T* d_mask, const Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    if (size == 1)
      d_mask[idx] = false;
    else if (idx == 0)
      d_mask[idx] = (d_in[idx] >> 32) == (d_in[idx + 1] >> 32);
    else if (idx == (size - 1))
      d_mask[idx] = (d_in[idx - 1] >> 32) == (d_in[idx] >> 32);
    else
      d_mask[idx] = ((d_in[idx - 1] >> 32) == (d_in[idx] >> 32)) || ((d_in[idx] >> 32) == (d_in[idx + 1] >> 32));
  }
}

template <typename T>
__host__ Count run_length_encode(T d_input, Count*& d_counts_out, const Count size) {
  void* d_temp_storage = nullptr;
  size_t temp_storage_bytes = 0;
  Vertex* d_unique_temp;
  Count* d_num_runs_temp;
  device_alloc(&d_unique_temp, size * sizeof(Vertex));
  device_alloc(&d_num_runs_temp, sizeof(Count));
  cub::DeviceRunLengthEncode::Encode(d_temp_storage, temp_storage_bytes, d_input, d_unique_temp, d_counts_out,
                                     d_num_runs_temp, size);
  device_alloc(&d_temp_storage, temp_storage_bytes);
  cub::DeviceRunLengthEncode::Encode(d_temp_storage, temp_storage_bytes, d_input, d_unique_temp, d_counts_out,
                                     d_num_runs_temp, size);
  Count num_runs;
  cudaMemcpy(&num_runs, d_num_runs_temp, sizeof(Count), cudaMemcpyDeviceToHost);
  device_free(d_temp_storage);
  device_free(d_unique_temp);
  device_free(d_num_runs_temp);
  return num_runs;
}

__global__ void gather_popc_array(Count* popc_array, WarpCount* popc_long, Count* d_set_ptr_u, Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    popc_array[idx] = static_cast<Count>(popc_long[d_set_ptr_u[idx]]);
  }
}

__global__ void compute_n_blocks_per_row(WarpCount* popc_long, Count* d_set_ptr_u, Count* popc_array,
                                         Count non_zero_rows, Count* d_i_values, Count size) {
  const Count idx = thread_index();
  if (idx < size) {
    Count i = binary_search_bounds(0u, non_zero_rows, d_set_ptr_u, idx);
    d_i_values[idx] = i;
    popc_long[idx] = (WarpCount{popc_array[i + 1]} - popc_long[idx] + 31) / 32;
  }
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

void count_triangles(const std::vector<PackedEdge>& cols_rows_zipped, Count nnz, const Config& config, bool print_info) {
  if (nnz == 0) {
    if (print_info) print_summary(config, 0, 0, 0, 0);
    return;
  }
  PackedEdge* d_cols_rows_zipped;
  device_alloc(&d_cols_rows_zipped, nnz * sizeof(PackedEdge));
  cudaMemcpy(d_cols_rows_zipped, cols_rows_zipped.data(), nnz * sizeof(PackedEdge), cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  radix_sort(d_cols_rows_zipped, nnz);
  nnz = unique(d_cols_rows_zipped, nnz);

  GlobalIndex* global_idxs;
  device_alloc(&global_idxs, nnz * sizeof(GlobalIndex));

  // -------- MATRIX L -------- //
  Mask* d_mask_l;
  device_alloc(&d_mask_l, nnz * sizeof(Mask));
  create_non_compact_mask_l<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, d_mask_l, nnz);
  // create global_idxs
  find_global_idxs<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, global_idxs, nnz);
  // sort d_mask_l using global_idxs
  radix_sort_pairs(global_idxs, d_mask_l, nnz);
  // compress elements of mask_d_l_ with same global_idx using or operation
  const Count compressed_size_l = compress_mask(global_idxs, d_mask_l, nnz, Or_Custom{});
  // create d_row_id_l
  Vertex* d_row_id_l;
  device_alloc(&d_row_id_l, compressed_size_l * sizeof(Vertex));
  modulo_N<<<blocks(compressed_size_l, 256), 256>>>(global_idxs, d_row_id_l, compressed_size_l);  // compressed rows
  // create d_set_ptr_l
  Count* d_set_ptr_l;
  device_alloc(&d_set_ptr_l, (N / 32 + 1) * sizeof(Count));
  cudaMemset(d_set_ptr_l, 0, (N / 32 + 1) * sizeof(Count));
  compute_histogram_l<<<blocks(compressed_size_l, 256), 256>>>(
      global_idxs, d_set_ptr_l + 1, compressed_size_l);
  inclusive_sum(d_set_ptr_l + 1, d_set_ptr_l + 1, N / 32);
  // -------- MATRIX L -------- //

  // PURGE ROWS WITH EXACTLY ONE 1
  uint8_t* d_mask;
  device_alloc(&d_mask, nnz * sizeof(uint8_t));
  flag_non_singletons<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, d_mask, nnz);
  PackedEdge* d_cols_rows_zipped_short;
  device_alloc(&d_cols_rows_zipped_short, nnz * sizeof(PackedEdge));
  nnz = device_select_flagged(d_cols_rows_zipped, d_cols_rows_zipped_short, d_mask, nnz);
  device_free(d_mask);
  device_free(d_cols_rows_zipped);
  d_cols_rows_zipped = d_cols_rows_zipped_short;

  // No remaining row can form a triangle. Avoid size - 1 in complete_sum.
  if (nnz == 0) {
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float elapsed = 0;
    cudaEventElapsedTime(&elapsed, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    device_free(d_cols_rows_zipped);
    device_free(global_idxs);
    device_free(d_mask_l);
    device_free(d_row_id_l);
    device_free(d_set_ptr_l);
    if (print_info) print_summary(config, 0, elapsed, 0, 0);
    return;
  }

  // -------- MATRIX U -------- //
  // Create d_mask_u
  Mask* d_mask_u;
  device_alloc(&d_mask_u, nnz * sizeof(Mask));
  create_non_compact_mask_u<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, d_mask_u, nnz);
  // Create d_idxs
  Vertex* d_idxs;
  device_alloc(&d_idxs, nnz * sizeof(Vertex));
  get_rows<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, d_idxs, nnz);
  // Create global_idxs_u
  find_global_idxs_u<<<blocks(nnz, 256), 256>>>(d_cols_rows_zipped, global_idxs, nnz);
  device_free(d_cols_rows_zipped);
  // Sort d_mask_u using global_idxs
  radix_sort_pairs(global_idxs, d_mask_u, nnz);
  // Compress elements of mask_d_u_ with SAME global_idx using OR operation
  const Count compressed_size_u = compress_mask(global_idxs, d_mask_u, nnz, Or_Custom{});
  // Create d_col_id_u
  Vertex* d_col_id_u;
  device_alloc(&d_col_id_u, compressed_size_u * sizeof(Vertex));
  modulo_N_32<<<blocks(compressed_size_u, 256), 256>>>(global_idxs, d_col_id_u, compressed_size_u);  // Compressed cols
  // Create d_set_ptr_u
  Count* d_set_ptr_u;
  // One offset per nonempty row plus the sentinel, even for sparse high-ID graphs.
  device_alloc(&d_set_ptr_u, (std::min(N, compressed_size_u) + 1) * sizeof(Count));
  Count non_zero_rows =
      run_length_encode(  // We use RLE instead of histogram to ignore ZEROs in rows (which are completely unnecessary)
          thrust::make_transform_iterator(global_idxs, divide_by_N_32()),  // Compressed rows (no need to store them)
          d_set_ptr_u, compressed_size_u);
  device_free(global_idxs);
  complete_sum(d_set_ptr_u, d_set_ptr_u, non_zero_rows);
  // -------- MATRIX U -------- //

  WarpCount* popc_long;
  device_alloc(&popc_long, (compressed_size_u + 1) * sizeof(WarpCount));
  complete_sum(thrust::make_transform_iterator(d_mask_u, Popc_Custom()), popc_long, compressed_size_u);
  // Create popc_array
  Count* popc_array;
  device_alloc(&popc_array, (non_zero_rows + 1) * sizeof(Count));
  gather_popc_array<<<blocks(non_zero_rows + 1, 256), 256>>>(popc_array, popc_long, d_set_ptr_u, non_zero_rows + 1);
  // Create d_i_values
  Count* d_i_values;
  device_alloc(&d_i_values, compressed_size_u * sizeof(Count));
  compute_n_blocks_per_row<<<blocks(compressed_size_u, 256), 256>>>(popc_long, d_set_ptr_u, popc_array, non_zero_rows,
                                                                    d_i_values, compressed_size_u);
  complete_sum(popc_long, popc_long, compressed_size_u);
  WarpCount* d_n_blocks_per_row = popc_long;
  WarpCount total_num_warps;
  cudaMemcpy(&total_num_warps, d_n_blocks_per_row + compressed_size_u, sizeof(WarpCount), cudaMemcpyDeviceToHost);
  uint64_t total_num_blocks = (total_num_warps + 3ULL) / 4ULL;  // A block will be 4 warps

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms_preprocessing = 0.0f;
  cudaEventElapsedTime(&ms_preprocessing, start, stop);

  TriangleCount triangle_count = 0, *d_result;
  device_alloc(&d_result, sizeof(TriangleCount));
  cudaMemset(d_result, 0, sizeof(TriangleCount));

  if (total_num_blocks > INT_MAX) throw std::logic_error("Grid size exceeds INT_MAX");
  dim3 threadsPerBlock(32, 4);

  cudaEventRecord(start);
  if (total_num_blocks > 0) {
    compute_binary_popcount_mma_9<<<static_cast<unsigned int>(total_num_blocks), threadsPerBlock>>>(
        d_mask_u, d_col_id_u, d_mask_l, d_row_id_l, d_set_ptr_l, d_idxs, d_result, popc_array,
        compressed_size_u, d_n_blocks_per_row, total_num_warps, d_i_values);
  }
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  device_free(d_mask_u);
  device_free(d_col_id_u);
  device_free(d_set_ptr_u);
  device_free(popc_array);
  device_free(d_idxs);
  device_free(d_mask_l);
  device_free(d_row_id_l);
  device_free(d_set_ptr_l);
  device_free(d_n_blocks_per_row);
  device_free(d_i_values);

  cudaMemcpy(&triangle_count, d_result, sizeof(TriangleCount), cudaMemcpyDeviceToHost);
  device_free(d_result);
  cudaDeviceSynchronize();

  if (print_info) {
    print_summary(config, total_num_blocks, ms_preprocessing, ms, triangle_count);
    print_last_cuda_error(__FILE__, __LINE__, __func__);
  }
}

void allocate_memory(void) {
  cudaMemPool_t mempool;
  cudaDeviceGetDefaultMemPool(&mempool, 0);
  uint64_t threshold = UINT64_MAX;
  cudaMemPoolSetAttribute(mempool, cudaMemPoolAttrReleaseThreshold, &threshold);
  // Allocate all GPU into the memory pool
  uint8_t* ptr;
  size_t free_byte, total_byte;
  cudaMemGetInfo(&free_byte, &total_byte);
  // Leave safety margin (5% is enough, usually)
  size_t to_allocate = free_byte * 0.95;
  device_alloc(&ptr, to_allocate);
  device_free(ptr);
}

int main(int argc, char* argv[]) {
  std::cout << "Thrust version: " << THRUST_MAJOR_VERSION << "." << THRUST_MINOR_VERSION << "."
            << THRUST_SUBMINOR_VERSION << std::endl;
  std::cout << "CUB version: " << CUB_VERSION << std::endl;

  Config config = program_options(argc, argv);
  std::cout << "Reading data from " << config.input_file << "...\n";
  std::vector<PackedEdge> cols_rows_zipped;
  try {
    read_mtx(config.input_file, cols_rows_zipped);
  } catch (const std::exception& error) {
    std::cerr << "Input error: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  const Count nnz = static_cast<Count>(cols_rows_zipped.size());

  cudaFree(0);  // Force creation of context
  cudaDeviceSynchronize();
  allocate_memory();
  const cudaError_t status = cudaMemcpyToSymbol(d_N, &N, sizeof(N));
  if (status != cudaSuccess) {
    std::cerr << "Cannot set matrix dimension: " << cudaGetErrorString(status) << '\n';
    return EXIT_FAILURE;
  }

  // Warmup
  count_triangles(cols_rows_zipped, nnz, config, false);

  // Benchmark
  cudaProfilerStart();
  count_triangles(cols_rows_zipped, nnz, config, true);
  cudaProfilerStop();

  return 0;
}
