/*
CUDA - average of N random integers in range <A;B> - with shared memory
*/
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cuda_runtime.h>

__host__
void errorexit(const char *s) {
    printf("\n%s",s);
    exit(EXIT_FAILURE);
}

// each block sums its part in shared memory, then only one atomicAdd per block goes to global memory
__global__ void computeSumSharedMemory(int *data, unsigned long long *globalSum, int N) {
    extern __shared__ long long partialSums[];

    int threadId = threadIdx.x;
    int globalId = blockIdx.x * blockDim.x + threadId;

    partialSums[threadId] = (globalId < N) ? data[globalId] : 0;
    __syncthreads();

    // tree reduction: 1024 -> 512 -> ... -> 1
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadId < s) {
            partialSums[threadId] += partialSums[threadId + s];
        }
        __syncthreads();
    }

    if (threadId == 0) {
        atomicAdd(globalSum, (unsigned long long)partialSums[0]);
    }
}

void generateRandomNumbers(int *arr, int N, int A, int B) {

	srand(time(NULL));

    for (int i = 0; i < N; i++) {
        arr[i] = A + rand() % (B - A + 1);
    }

}

int main(int argc,char **argv) {

    int threadsinblock=1024;
    int blocksingrid;

    int N, A, B;
    cudaEvent_t start, stop;
    float milliseconds = 0;
    cudaEvent_t kernelStart, kernelStop;
    float kernelMilliseconds = 0;

    printf("Enter number of elements, A and B: \n");
    scanf("%d %d %d", &N, &A, &B);


	int *randomNumbers = (int *)malloc(N * sizeof(int));
    if (randomNumbers == NULL) {
        printf("Memory allocation failed.\n");
        return 1;
    }

	generateRandomNumbers(randomNumbers, N,A,B);

	blocksingrid = (N + threadsinblock - 1) / threadsinblock;

	printf("The kernel will run with: %d blocks\n", blocksingrid);

	int *randomNumbersDevice;
	unsigned long long sumHost = 0, *sumDevice;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

	cudaMalloc((void **)&randomNumbersDevice, N * sizeof(int));
    cudaMalloc((void **)&sumDevice, sizeof(unsigned long long));

    cudaMemcpy(randomNumbersDevice, randomNumbers, N * sizeof(int), cudaMemcpyHostToDevice);

    cudaMemset(sumDevice, 0, sizeof(unsigned long long));

    int sharedMemorySize = threadsinblock * sizeof(long long);

    // second measurement - kernel only, without memory copies
    cudaEventCreate(&kernelStart);
    cudaEventCreate(&kernelStop);
    cudaEventRecord(kernelStart, 0);

    computeSumSharedMemory<<<blocksingrid, threadsinblock, sharedMemorySize>>>(randomNumbersDevice, sumDevice, N);

    cudaEventRecord(kernelStop, 0);
    cudaEventSynchronize(kernelStop);
    cudaEventElapsedTime(&kernelMilliseconds, kernelStart, kernelStop);

    cudaMemcpy(&sumHost, sumDevice, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    cudaEventRecord(stop, 0);

    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&milliseconds, start, stop);

    // check on CPU
    long long sumCpu = 0;
    for (int i = 0; i < N; i++) {
        sumCpu += randomNumbers[i];
    }

    printf("GPU average = %f\n", (double)(long long)sumHost / N);
    printf("CPU average = %f\n", (double)sumCpu / N);


    printf("Kernel time: %.3f ms\n", kernelMilliseconds);
    printf("Total time (with memory copies): %.3f ms\n", milliseconds);

    free(randomNumbers);
    cudaFree(randomNumbersDevice);
    cudaFree(sumDevice);

    return 0;

}
