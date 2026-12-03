/*
CUDA + OpenMP - Mandelbrot set computed together by GPU and all CPU cores
Compile:
  nvcc -c mandelbrot.cu -o mandelbrot.o
  nvcc -Xcompiler -fopenmp main.c mandelbrot.o -o mandelbrot

Rows are taken from a shared counter:
  - OpenMP thread 0 drives the GPU and takes big chunks of rows (GPU_CHUNK)
  - other OpenMP threads compute single rows on CPU
Whoever is free takes the next rows, so GPU and CPU finish at the same time.

Note: GPU is ~10x faster than all CPU cores, so CPU can add at most ~10%.
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "mandelbrot.h"

#define GPU_CHUNK 128

void gpuInit(int maxRows);
void gpuCompute(int *image, int rowStart, int rows);
void gpuFree();

void cpuRow(int *image, int row) {
  for (int x = 0; x < WIDTH; x++) {
    image[row * WIDTH + x] = mandelbrot(x, row);
  }
}

// pixels different than in reference (GPU uses FMA - a bit different rounding than CPU)
long countDifferent(int *a, int *b) {
  long different = 0;
  for (int i = 0; i < WIDTH * HEIGHT; i++) {
    if (a[i] != b[i]) different++;
  }
  return different;
}

int main(int argc, char **argv) {
  int size = WIDTH * HEIGHT * sizeof(int);
  int *reference = (int *)malloc(size);
  int *image = (int *)malloc(size);
  double start, tOneThread, tOpenMP, tGPU, tHybrid;

  gpuInit(GPU_CHUNK);
  gpuCompute(image, 0, 1); //first call initializes CUDA - do not measure it

  //1. CPU - one thread
  start = omp_get_wtime();
  for (int row = 0; row < HEIGHT; row++) cpuRow(reference, row);
  tOneThread = omp_get_wtime() - start;

  //2. CPU - OpenMP; dynamic, because rows in the middle of the image take much longer
  start = omp_get_wtime();
  #pragma omp parallel for schedule(dynamic)
  for (int row = 0; row < HEIGHT; row++) cpuRow(image, row);
  tOpenMP = omp_get_wtime() - start;

  //3. GPU only
  memset(image, 0, size);
  start = omp_get_wtime();
  for (int row = 0; row < HEIGHT; row += GPU_CHUNK) gpuCompute(image, row, GPU_CHUNK);
  tGPU = omp_get_wtime() - start;
  long gpuDiff = countDifferent(image, reference);

  //4. GPU + OpenMP together
  memset(image, 0, size);
  //leave one hardware thread free for the system and the CUDA driver -
  //with all of them busy the GPU thread waits for CPU time and the GPU stays idle
  int hybridThreads = omp_get_num_procs() - 1;
  int nextRow = 0, gpuRows = 0;
  start = omp_get_wtime();
  #pragma omp parallel num_threads(hybridThreads)
  {
    int isGpu = omp_get_thread_num() == 0;
    int chunk = isGpu ? GPU_CHUNK : 1;

    while (1) {
      int row;
      #pragma omp atomic capture
      { row = nextRow; nextRow += chunk; }

      if (row >= HEIGHT) break;
      int rows = (row + chunk <= HEIGHT) ? chunk : HEIGHT - row;

      if (isGpu) {
        gpuCompute(image, row, rows);
        gpuRows += rows;
      } else {
        cpuRow(image, row);
      }
    }
  }
  tHybrid = omp_get_wtime() - start;
  long hybridDiff = countDifferent(image, reference);

  printf("Image %dx%d, max %d iterations, %d CPU threads (%d in GPU + OpenMP)\n\n", WIDTH, HEIGHT, MAX_ITER, omp_get_max_threads(), hybridThreads);
  printf("CPU 1 thread:   %8.1f ms\n", tOneThread * 1000);
  printf("CPU OpenMP:     %8.1f ms  (%.1fx)\n", tOpenMP * 1000, tOneThread / tOpenMP);
  printf("GPU:            %8.1f ms  (%.1fx)  different pixels: %ld\n", tGPU * 1000, tOneThread / tGPU, gpuDiff);
  printf("GPU + OpenMP:   %8.1f ms  (%.1fx)  different pixels: %ld\n", tHybrid * 1000, tOneThread / tHybrid, hybridDiff);
  printf("\nIn GPU + OpenMP the GPU computed %d of %d rows, CPU the rest\n", gpuRows, HEIGHT);

  gpuFree();
  free(reference);
  free(image);
  return 0;
}
