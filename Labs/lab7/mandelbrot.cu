/*
CUDA part - computes a range of rows of the Mandelbrot image on GPU
*/
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "mandelbrot.h"

static int *dImage = NULL;

void errorexit(const char *s) {
    printf("\n%s\n",s);
    exit(EXIT_FAILURE);
}

__global__
void mandelbrotKernel(int *image, int rowStart, int rows) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < WIDTH && y < rows) {
        image[y * WIDTH + x] = mandelbrot(x, rowStart + y);
    }
}

//allocate GPU memory once - for the biggest chunk of rows
extern "C" void gpuInit(int maxRows) {
    if (cudaSuccess != cudaMalloc((void **)&dImage, maxRows * WIDTH * sizeof(int)))
        errorexit("Error allocating memory on the GPU");
}

//compute rows <rowStart; rowStart+rows) and copy them into image on host
extern "C" void gpuCompute(int *image, int rowStart, int rows) {
    dim3 threads(32, 8);
    dim3 blocks((WIDTH + threads.x - 1) / threads.x, (rows + threads.y - 1) / threads.y);

    mandelbrotKernel<<<blocks, threads>>>(dImage, rowStart, rows);
    if (cudaSuccess != cudaGetLastError())
        errorexit("Error during kernel launch");

    if (cudaSuccess != cudaMemcpy(&image[rowStart * WIDTH], dImage, rows * WIDTH * sizeof(int), cudaMemcpyDeviceToHost))
        errorexit("Error copying results");
}

extern "C" void gpuFree() {
    cudaFree(dImage);
}
