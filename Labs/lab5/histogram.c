/*
OpenMP - histogram of N random numbers in range <0;MAX>
Compile: gcc -fopenmp histogram.c -o histogram

Synchronization: each thread counts into its own local histogram (no synchronization needed),
then adds it to the global histogram inside "omp critical".
Why critical: it runs only once per thread (e.g. 16 times), not once per element (N times).
atomic or lock on every element would mean N synchronizations and threads waiting on the same bins.
*/
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <omp.h>

#define MAX 100

int main(int argc, char **argv) {

  int N = 100000000;
  int *numbers = (int *)malloc(N * sizeof(int));
  int histogram[MAX + 1] = {0};

  if (!numbers) {
    printf("Memory allocation failed.\n");
    return 1;
  }

  srand(1234);
  for (int i = 0; i < N; i++) {
    numbers[i] = rand() % (MAX + 1);
  }

  double start = omp_get_wtime();

  #pragma omp parallel
  {
    int local[MAX + 1] = {0};

    //each thread gets its own part of the array - no shared writes here
    #pragma omp for
    for (int i = 0; i < N; i++) {
      local[numbers[i]]++;
    }

    //only one thread at a time adds its local result to the global histogram
    #pragma omp critical
    {
      for (int b = 0; b <= MAX; b++) {
        histogram[b] += local[b];
      }
    }
  }

  double parallelTime = omp_get_wtime() - start;

  //the same on one thread - for comparison
  int sequential[MAX + 1] = {0};
  start = omp_get_wtime();
  for (int i = 0; i < N; i++) {
    sequential[numbers[i]]++;
  }
  double sequentialTime = omp_get_wtime() - start;

  long total = 0;
  for (int b = 0; b <= MAX; b++) {
    printf("%d occurs %d times\n", b, histogram[b]);
    total += histogram[b];
    assert(histogram[b] == sequential[b]);
  }

  //assertion from the task - sum of the histogram must be equal to N
  assert(total == N);
  printf("Total numbers = %ld (N = %d) - assertion OK\n", total, N);

  printf("Threads: %d\n", omp_get_max_threads());
  printf("Parallel time:   %.3f ms\n", parallelTime * 1000);
  printf("Sequential time: %.3f ms\n", sequentialTime * 1000);

  free(numbers);
  return 0;
}
