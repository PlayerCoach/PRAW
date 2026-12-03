/*
CUDA - quick sort with dynamic parallelism
Compile: nvcc -rdc=true quicksort.cu -o quicksort
*/
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cuda_runtime.h>

#define N 100000
#define MAX_DEPTH 16       // deeper than this -> no more child kernels
#define SMALL_SIZE 32      // small parts are sorted with insertion sort

__host__
void errorexit(const char *s) {
    printf("\n%s\n",s);
    exit(EXIT_FAILURE);
}

__device__
void swap(int *a, int *b) {
    int tmp = *a;
    *a = *b;
    *b = tmp;
}

__device__
void insertionSort(int *data, int left, int right) {
    for (int i = left + 1; i <= right; i++) {
        int value = data[i];
        int j = i - 1;
        while (j >= left && data[j] > value) {
            data[j + 1] = data[j];
            j--;
        }
        data[j + 1] = value;
    }
}

// sorts data[left..right]
__global__
void quickSort(int *data, int left, int right, int depth) {
    if (depth >= MAX_DEPTH || right - left < SMALL_SIZE) {
        insertionSort(data, left, right);
        return;
    }

    // partition - middle element as pivot, moved to the end
    int middle = (left + right) / 2;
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

    // both halves are sorted by child kernels, each in its own stream so they can run at the same time
    cudaStream_t s1, s2;

    cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
    quickSort<<<1, 1, 0, s1>>>(data, left, i - 1, depth + 1);
    cudaStreamDestroy(s1);

    cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
    quickSort<<<1, 1, 0, s2>>>(data, i + 1, right, depth + 1);
    cudaStreamDestroy(s2);
}

int main(int argc, char **argv) {
    cudaEvent_t start, stop;
    float milliseconds = 0;

    int *hData = (int *)malloc(N * sizeof(int));
    if (!hData) errorexit("Error allocating memory on the host");

    srand(time(NULL));
    for (int i = 0; i < N; i++) {
        hData[i] = rand() % 1000000;
    }

    // every kernel can launch 2 children, so allow enough pending launches
    if (cudaSuccess != cudaDeviceSetLimit(cudaLimitDevRuntimePendingLaunchCount, 1 << (MAX_DEPTH + 1)))
        errorexit("Error setting pending launch limit");

    int *dData = NULL;
    if (cudaSuccess != cudaMalloc((void **)&dData, N * sizeof(int)))
        errorexit("Error allocating memory on the GPU");

    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    cudaMemcpy(dData, hData, N * sizeof(int), cudaMemcpyHostToDevice);

    quickSort<<<1, 1>>>(dData, 0, N - 1, 0);
    if (cudaSuccess != cudaGetLastError())
        errorexit("Error during kernel launch");

    // waits for the parent and all its children
    cudaDeviceSynchronize();

    cudaMemcpy(hData, dData, N * sizeof(int), cudaMemcpyDeviceToHost);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);

    // check result
    int sorted = 1;
    for (int i = 1; i < N; i++) {
        if (hData[i - 1] > hData[i]) {
            sorted = 0;
            break;
        }
    }

    printf("First 10 elements: ");
    for (int i = 0; i < 10; i++) printf("%d ", hData[i]);
    printf("\nArray is %s\n", sorted ? "sorted" : "NOT sorted");
    printf("Kernel execution time: %.3f ms\n", milliseconds);

    free(hData);
    cudaFree(dData);
    return 0;
}
