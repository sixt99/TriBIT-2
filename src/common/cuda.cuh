#pragma once

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <tuple>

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

template <typename T>
void device_alloc(T** devPtr, size_t size, cudaStream_t stream = 0) {
  int device;
  cudaGetDevice(&device);
  cudaMemPool_t pool;
  cudaDeviceGetDefaultMemPool(&pool, device);
  cudaError_t status = cudaMallocFromPoolAsync(devPtr, size, pool, stream);
  if (status == cudaErrorMemoryAllocation) {
    // Under memory pressure, asynchronous frees from an earlier
    // phase may be pending. Drain this stream and return unused
    // pool pages before retrying one allocation.
    cudaGetLastError();
    status = cudaStreamSynchronize(0);
    if (status == cudaSuccess) status = cudaMemPoolTrimTo(pool, 0);
    if (status == cudaSuccess) status = cudaMallocFromPoolAsync(devPtr, size, pool, stream);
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

// Grow on demand during warmup and reuse the pool for the measured run.
void configure_memory_pool(int device = 0) {
  cudaMemPool_t mempool;
  cudaDeviceGetDefaultMemPool(&mempool, device);
  uint64_t threshold = UINT64_MAX;
  cudaMemPoolSetAttribute(mempool, cudaMemPoolAttrReleaseThreshold, &threshold);
}

__global__ void sum_partials(TriangleCount* tc_partials) {
  using Sum = cub::BlockReduce<TriangleCount, 256>;
  __shared__ typename Sum::TempStorage storage;
  TriangleCount subtotal = 0;
  for (Count i = threadIdx.x; i < partial_count; i += blockDim.x) subtotal += tc_partials[i];
  const TriangleCount tc = Sum(storage).Sum(subtotal);
  if (threadIdx.x == 0) tc_partials[0] = tc;
}
