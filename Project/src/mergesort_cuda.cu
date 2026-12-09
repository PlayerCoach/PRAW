/*
Merge sort - CUDA version (project stage 3)

Compile: nvcc -O3 -arch=native mergesort_cuda.cu -o mergesort_cuda
         (as mergesort_cuda.c, e.g. from eNauczanie, add -x cu so nvcc treats it as CUDA:
          nvcc -O3 -arch=native -x cu mergesort_cuda.c -o mergesort_cuda)
Run:     ./mergesort_cuda [N] [runs]        default: N = 50 000 000, runs = 10

The same bottom-up merge sort as in the OpenMP version, in two phases:
  1. Tile sort: every block sorts TILE elements in shared memory.
  2. Global merge passes: runs of length TILE, 2*TILE, ... are merged until one run is left.
     Every GPU thread merges ELEMS_PER_THREAD output elements (merge path, see mergepath.h).

Two ways of running it on the GPU are compared:
  - multiple kernels: one kernel for phase 1 + one kernel launch per merge pass;
    the end of a kernel is the synchronization point between passes
  - single kernel:    everything in one cooperative kernel; passes are separated with grid.sync()
thrust::sort is measured as a reference. Every result is checked with std::sort.
*/
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include "common.h"
#include "mergepath.h"

namespace cg = cooperative_groups;

#define TILE 1024              // phase 1: elements per block = threads per block (1 element per thread)
#define ELEMS_PER_THREAD 16    // phase 2: output elements merged by one thread in one pass
#define MERGE_BLOCK 256        // phase 2: threads per block in the multi-kernel version

#define CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
      printf("CUDA error: %s (%s:%d)\n", cudaGetErrorString(err), __FILE__, __LINE__); \
      exit(1); \
    } \
  } while (0)

// number of elements in a[0..n) smaller than x / smaller or equal to x
__device__ int lowerBound(const int *a, int n, int x) {
  int lo = 0, hi = n;
  while (lo < hi) { int m = (lo + hi) / 2; if (a[m] < x) lo = m + 1; else hi = m; }
  return lo;
}
__device__ int upperBound(const int *a, int n, int x) {
  int lo = 0, hi = n;
  while (lo < hi) { int m = (lo + hi) / 2; if (a[m] <= x) lo = m + 1; else hi = m; }
  return lo;
}

// Phase 1: one block sorts one tile in shared memory, one element per thread.
// In each pass every element computes its new place by itself:
//   new position = position in its own run + number of elements before it in the other run
__device__ void sortTile(int *data, long long n, long long tile, int *src, int *dst) {
  long long start = tile * TILE;
  int len = (int)min((long long)TILE, n - start);
  int p = threadIdx.x;

  src[p] = p < len ? data[start + p] : INT_MAX;   // last tile: padding goes to the end and is not written back
  __syncthreads();

  for (int width = 1; width < TILE; width *= 2) {
    int x = src[p];
    int pairStart = p / (2 * width) * (2 * width);
    int newPos;
    if (p < pairStart + width) {
      newPos = p + lowerBound(src + pairStart + width, width, x);          // left run: elements < x on the right
    } else {
      newPos = p - width + upperBound(src + pairStart, width, x);          // right run: elements <= x on the left
    }
    dst[newPos] = x;
    __syncthreads();
    int *t = src; src = dst; dst = t;
  }

  if (p < len) data[start + p] = src[p];
}

// ---------- multiple kernels ----------

__global__ void __launch_bounds__(TILE) tileSortKernel(int *data, long long n) {
  __shared__ int a[TILE], b[TILE];
  sortTile(data, n, blockIdx.x, a, b);
}

__global__ void mergePassKernel(const int *src, int *dst, long long n, long long width) {
  long long begin = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * ELEMS_PER_THREAD;
  if (begin < n) {
    mergePassRange(src, dst, n, width, begin, min(begin + ELEMS_PER_THREAD, n));
  }
}

// returns the buffer that holds the result (data or tmp)
int *sortMultiKernel(int *data, int *tmp, long long n) {
  long long tiles = (n + TILE - 1) / TILE;
  tileSortKernel<<<tiles, TILE>>>(data, n);

  long long threads = (n + ELEMS_PER_THREAD - 1) / ELEMS_PER_THREAD;
  long long blocks = (threads + MERGE_BLOCK - 1) / MERGE_BLOCK;
  int *src = data, *dst = tmp;
  for (long long width = TILE; width < n; width *= 2) {
    mergePassKernel<<<blocks, MERGE_BLOCK>>>(src, dst, n, width);
    std::swap(src, dst);
  }
  CHECK(cudaGetLastError());
  return src;
}

// ---------- single kernel ----------

// Only as many blocks as fit on the GPU at the same time (required by grid.sync()),
// so every block / thread loops over many tiles / output parts.
__global__ void __launch_bounds__(TILE) singleSortKernel(int *data, int *tmp, long long n) {
  __shared__ int a[TILE], b[TILE];
  cg::grid_group grid = cg::this_grid();

  long long tiles = (n + TILE - 1) / TILE;
  for (long long t = blockIdx.x; t < tiles; t += gridDim.x) {
    sortTile(data, n, t, a, b);
    __syncthreads();
  }
  grid.sync();

  long long first = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * ELEMS_PER_THREAD;
  long long step = (long long)gridDim.x * blockDim.x * ELEMS_PER_THREAD;
  int *src = data, *dst = tmp;
  for (long long width = TILE; width < n; width *= 2) {
    for (long long begin = first; begin < n; begin += step) {
      mergePassRange(src, dst, n, width, begin, min(begin + ELEMS_PER_THREAD, n));
    }
    grid.sync();   // the whole pass must be finished before the next one reads it
    int *t = src; src = dst; dst = t;
  }
}

int singleKernelBlocks = 0;

int *sortSingleKernel(int *data, int *tmp, long long n) {
  void *args[] = {&data, &tmp, &n};
  CHECK(cudaLaunchCooperativeKernel((void *)singleSortKernel, singleKernelBlocks, TILE, args));

  // the same number of passes as in the kernel decides where the result is
  int *src = data, *dst = tmp;
  for (long long width = TILE; width < n; width *= 2) std::swap(src, dst);
  return src;
}

// ---------- thrust (reference) ----------

int *sortThrust(int *data, int *tmp, long long n) {
  thrust::sort(thrust::device, data, data + n);
  return data;
}

// ---------- measurement ----------

typedef int *(*SortFunction)(int *, int *, long long);

Stats measure(const char *name, SortFunction sort, const int *dInput, int *dData, int *dTmp, long long n,
              int runs, const std::vector<int> &expected, std::vector<int> &result) {
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  std::vector<double> times;

  for (int r = -1; r < runs; r++) {  // run -1 = warm-up, not measured
    CHECK(cudaMemcpy(dData, dInput, n * sizeof(int), cudaMemcpyDeviceToDevice));

    CHECK(cudaEventRecord(start));
    int *dResult = sort(dData, dTmp, n);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    if (r >= 0) times.push_back(ms / 1000.0);

    CHECK(cudaMemcpy(result.data(), dResult, n * sizeof(int), cudaMemcpyDeviceToHost));
    if (result != expected) {
      printf("ERROR: wrong result - %s\n", name);
      exit(1);
    }
  }

  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  return stats(times);
}

int main(int argc, char **argv) {
  long long n = argc > 1 ? atoll(argv[1]) : 50000000;
  int runs = argc > 2 ? atoi(argv[2]) : 10;

  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  if (!prop.cooperativeLaunch) {
    printf("This GPU does not support cooperative launch (needed by the single kernel version)\n");
    return 1;
  }
  int blocksPerSM;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, singleSortKernel, TILE, 0));
  singleKernelBlocks = blocksPerSM * prop.multiProcessorCount;

  printf("Merge sort - CUDA\n");
  printf("GPU: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
  printf("N = %lld random ints, %d runs per measurement\n\n", n, runs);

  std::vector<int> input = randomData(n);
  std::vector<int> expected = input;
  std::sort(expected.begin(), expected.end());
  std::vector<int> result(n);

  int *dInput, *dData, *dTmp;
  CHECK(cudaMalloc(&dInput, n * sizeof(int)));
  CHECK(cudaMalloc(&dData, n * sizeof(int)));
  CHECK(cudaMalloc(&dTmp, n * sizeof(int)));

  // copying to and from the GPU - measured separately, the same for every version
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  std::vector<double> copyTimes;
  for (int r = 0; r < runs; r++) {
    CHECK(cudaEventRecord(start));
    CHECK(cudaMemcpy(dInput, input.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(result.data(), dInput, n * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    copyTimes.push_back(ms / 1000.0);
  }

  long long passes = 0;
  for (long long width = TILE; width < n; width *= 2) passes++;

  Stats multi = measure("multiple kernels", sortMultiKernel, dInput, dData, dTmp, n, runs, expected, result);
  Stats single = measure("single kernel", sortSingleKernel, dInput, dData, dTmp, n, runs, expected, result);
  Stats thrustSort = measure("thrust::sort", sortThrust, dInput, dData, dTmp, n, runs, expected, result);
  Stats copy = stats(copyTimes);

  printf("Version                                | Mean [s]  | Uncertainty [s]\n");
  printf("---------------------------------------|-----------|----------------\n");
  printf("Single kernel (1 launch, %3d blocks)   | %9.5f | %15.5f\n", singleKernelBlocks, single.mean, single.uncertainty);
  printf("Multiple kernels (%2lld launches)         | %9.5f | %15.5f\n", passes + 1, multi.mean, multi.uncertainty);
  printf("thrust::sort (reference)               | %9.5f | %15.5f\n", thrustSort.mean, thrustSort.uncertainty);
  printf("Copy to GPU + back (not included above)| %9.5f | %15.5f\n", copy.mean, copy.uncertainty);
  printf("\nSpeed-up of single kernel over multiple kernels: %.3fx\n", multi.mean / single.mean);
  printf("All results are equal to std::sort.\n");

  CHECK(cudaFree(dInput));
  CHECK(cudaFree(dData));
  CHECK(cudaFree(dTmp));
  return 0;
}
