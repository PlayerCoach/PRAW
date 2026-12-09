/*
Merge sort - OpenMP version (project stage 2)

Compile: g++ -O3 -fopenmp mergesort_omp.cpp -o mergesort_omp
Run:     ./mergesort_omp [N] [runs]        default: N = 50 000 000, runs = 10

Bottom-up merge sort in two phases:
  1. The array is cut into chunks of CHUNK elements. Each thread sorts whole chunks on its own
     (insertion sort of short runs + merge passes) - a chunk fits in the core's L2 cache.
  2. Global merge passes: runs of length CHUNK, 2*CHUNK, ... are merged until one run is left.
     In every pass each thread gets an equal part of the output (merge path, see mergepath.h).

The program sorts the same data with 1, 2, 4, 8, ... threads and checks every result with std::sort.
*/
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
#include "common.h"
#include "mergepath.h"

const long long CHUNK = 1 << 15;  // 32768 ints = 128 KB, fits in L2 cache of one core
const long long RUN = 32;         // runs this short are sorted with insertion sort

void insertionSort(int *a, long long n) {
  for (long long i = 1; i < n; i++) {
    int value = a[i];
    long long j = i - 1;
    while (j >= 0 && a[j] > value) {
      a[j + 1] = a[j];
      j--;
    }
    a[j + 1] = value;
  }
}

// phase 1: one thread sorts one chunk; tmp is the helper buffer of the same size
void sortChunk(int *data, int *tmp, long long n) {
  for (long long s = 0; s < n; s += RUN) {
    insertionSort(data + s, std::min(RUN, n - s));
  }

  int *src = data, *dst = tmp;
  for (long long width = RUN; width < n; width *= 2) {
    mergePassRange(src, dst, n, width, 0, n);
    std::swap(src, dst);
  }
  if (src != data) memcpy(data, src, n * sizeof(int));
}

void mergeSortOmp(std::vector<int> &data, std::vector<int> &tmp, int threads) {
  long long n = data.size();

  // phase 1 - chunks are independent; dynamic, because the last chunk can be shorter
  #pragma omp parallel for schedule(dynamic) num_threads(threads)
  for (long long c = 0; c < n; c += CHUNK) {
    sortChunk(&data[c], &tmp[c], std::min(CHUNK, n - c));
  }

  // phase 2 - every pass is split into `threads` equal parts of the output
  int *src = data.data(), *dst = tmp.data();
  for (long long width = CHUNK; width < n; width *= 2) {
    #pragma omp parallel num_threads(threads)
    {
      int t = omp_get_thread_num(), count = omp_get_num_threads();
      mergePassRange(src, dst, n, width, n * t / count, n * (t + 1) / count);
    }
    std::swap(src, dst);
  }

  if (src != data.data()) data.swap(tmp);  // the result is in tmp - swap the vectors, no copying
}

int main(int argc, char **argv) {
  long long n = argc > 1 ? atoll(argv[1]) : 50000000;
  int runs = argc > 2 ? atoi(argv[2]) : 10;
  int maxThreads = omp_get_num_procs();

  printf("Merge sort - OpenMP\n");
  printf("N = %lld random ints, %d runs per measurement, %d logical CPUs\n\n", n, runs, maxThreads);

  std::vector<int> input = randomData(n);

  // reference result (and reference time) from std::sort
  std::vector<int> expected = input;
  double start = omp_get_wtime();
  std::sort(expected.begin(), expected.end());
  printf("std::sort (1 thread, reference): %.3f s\n\n", omp_get_wtime() - start);

  std::vector<int> threadCounts;
  for (int t = 1; t < maxThreads; t *= 2) threadCounts.push_back(t);
  threadCounts.push_back(maxThreads);

  std::vector<int> data(n), tmp(n);
  double oneThread = 0;

  printf("Threads | Mean [s] | Uncertainty [s] | Speed-up | Efficiency\n");
  printf("--------|----------|-----------------|----------|-----------\n");

  for (int threads : threadCounts) {
    std::vector<double> times;
    for (int r = 0; r < runs; r++) {
      data = input;                        // copying is not measured
      start = omp_get_wtime();
      mergeSortOmp(data, tmp, threads);
      times.push_back(omp_get_wtime() - start);

      if (data != expected) {
        printf("ERROR: wrong result for %d threads\n", threads);
        return 1;
      }
    }

    Stats s = stats(times);
    if (threads == 1) oneThread = s.mean;
    double speedup = oneThread / s.mean;
    printf("%7d | %8.4f | %15.4f | %7.2fx | %8.1f%%\n", threads, s.mean, s.uncertainty, speedup, speedup / threads * 100);
  }

  printf("\nAll results are equal to std::sort.\n");
  return 0;
}
