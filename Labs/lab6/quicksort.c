/*
OpenMP - quick sort with nested parallelism (without tasks)
Compile: gcc -fopenmp quicksort.c -o quicksort

After partition both halves are sorted by "parallel sections" with 2 threads.
Each section calls quickSort again, which opens a new (nested) parallel region.
*/
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N 10000000
#define MAX_DEPTH 4        // 2^4 = 16 threads at the deepest level
#define SMALL_SIZE 10000   // smaller parts are not worth a new parallel region

void swap(int *a, int *b) {
  int tmp = *a;
  *a = *b;
  *b = tmp;
}

// middle element as pivot, moved to the end
int partition(int *data, int left, int right) {
  int middle = left + (right - left) / 2;
  swap(&data[middle], &data[right]);
  int pivot = data[right];

  int i = left;
  for (int j = left; j < right; j++) {
    if (data[j] < pivot) {
      swap(&data[i], &data[j]);
      i++;
    }
  }
  swap(&data[i], &data[right]);
  return i;
}

// sorts data[left..right]
void quickSort(int *data, int left, int right, int depth) {
  if (left >= right) return;

  int p = partition(data, left, right);

  if (depth < MAX_DEPTH && right - left > SMALL_SIZE) {
    //two threads - one per half; each of them can open its own parallel region again
    #pragma omp parallel sections num_threads(2)
    {
      #pragma omp section
      quickSort(data, left, p - 1, depth + 1);

      #pragma omp section
      quickSort(data, p + 1, right, depth + 1);
    }
  } else {
    quickSort(data, left, p - 1, depth + 1);
    quickSort(data, p + 1, right, depth + 1);
  }
}

int isSorted(int *data, int n) {
  for (int i = 1; i < n; i++) {
    if (data[i - 1] > data[i]) return 0;
  }
  return 1;
}

int main(int argc, char **argv) {

  omp_set_max_active_levels(MAX_DEPTH); //enables nested parallelism (newer version of omp_set_nested)
  omp_set_dynamic(0);                   //do not let OpenMP reduce number of threads

  int *data = (int *)malloc(N * sizeof(int));
  int *copy = (int *)malloc(N * sizeof(int));
  if (!data || !copy) {
    printf("Memory allocation failed.\n");
    return 1;
  }

  srand(1234);
  for (int i = 0; i < N; i++) {
    data[i] = rand();
    copy[i] = data[i];
  }

  //parallel version
  double start = omp_get_wtime();
  quickSort(data, 0, N - 1, 0);
  double parallelTime = omp_get_wtime() - start;

  //sequential version - starting at MAX_DEPTH means no parallel regions are opened
  start = omp_get_wtime();
  quickSort(copy, 0, N - 1, MAX_DEPTH);
  double sequentialTime = omp_get_wtime() - start;

  printf("Parallel:   %s, %.3f ms\n", isSorted(data, N) ? "sorted" : "NOT sorted", parallelTime * 1000);
  printf("Sequential: %s, %.3f ms\n", isSorted(copy, N) ? "sorted" : "NOT sorted", sequentialTime * 1000);
  printf("Speedup: %.2fx\n", sequentialTime / parallelTime);

  free(data);
  free(copy);
  return 0;
}
