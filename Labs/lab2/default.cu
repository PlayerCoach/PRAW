/*
CUDA - generation of array of N elements and calculates histogram of numbers <0;MAX> - no streams
*/
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define DEBUG 0
#define MAX 100
__host__
void errorexit(const char *s) {
		printf("\n%s\n",s); 
		exit(EXIT_FAILURE);   
}

__host__ 
void generate(int *matrix, int matrixSize) {
	srand(time(NULL));
	for(int i=0; i<matrixSize; i++) {
		matrix[i] = rand()%(MAX+1);
	}
}

__global__ 
void calculation(int *matrix, int *histogram, int matrixSize) {
		int my_index=blockIdx.x*blockDim.x+threadIdx.x;
		if(my_index < matrixSize) {
			atomicAdd(&histogram[matrix[my_index]], 1);
		} 
}

int main(int argc,char **argv) {

	//define array size and allocate memory on host
	int matrixSize=10000000;
	int *hMatrix=(int*)malloc(matrixSize*sizeof(int));
	cudaEvent_t start, stop;
    float milliseconds = 0;

	//generate random numbers
	generate(hMatrix, matrixSize);

	if(DEBUG) {
		printf("Generated numbers: \n");
		for(int i=0; i<matrixSize; i++) {
			printf("%d ", hMatrix[i]);
		}
		printf("\n");
	}

	//allocate memory for histogram - host
	int histogramSize=(MAX+1)*sizeof(int);
	int *hHistogram=(int*)malloc(histogramSize);

	//allocate memory for histogram and array - device
	int *dHistogram=NULL;
	int *dMatrix=NULL;

	cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

	if (cudaSuccess!=cudaMalloc((void **)&dHistogram,histogramSize))
			errorexit("Error allocating memory on the GPU");

	if (cudaSuccess!=cudaMalloc((void **)&dMatrix,matrixSize*sizeof(int)))
			errorexit("Error allocating memory on the GPU");

	//initialize histogram with 0
	if (cudaSuccess!=cudaMemset(dHistogram,0, histogramSize))
			errorexit("Error initializing memory on the GPU");

	//copy array to device
	if (cudaSuccess!=cudaMemcpy(dMatrix,hMatrix,matrixSize*sizeof(int),cudaMemcpyHostToDevice))
		 errorexit("Error copying input data to device");

	int threadsinblock=1024;
	int blocksingrid=1+((matrixSize-1)/threadsinblock); 

	//run kernel on GPU 
	calculation<<<blocksingrid, threadsinblock>>>(dMatrix, dHistogram, matrixSize);

	//copy results from GPU
	if (cudaSuccess!=cudaMemcpy(hHistogram, dHistogram, histogramSize,cudaMemcpyDeviceToHost))
		 errorexit("Error copying results");

	cudaEventRecord(stop, 0);

    // Wait for the stop event to finish
    cudaEventSynchronize(stop);

    // Calculate elapsed time
    cudaEventElapsedTime(&milliseconds, start, stop);

	int total=0;
	for(int i=0; i<=MAX; i++) {
		printf("%d occurs %d times\n", i, hHistogram[i]);
		total+=hHistogram[i];
	}
	printf("Found %d total numbers \n", total);
	printf("Kernel execution time: %.3f ms\n", milliseconds);
	//Free memory
	free(hHistogram);
	free(hMatrix);

	if (cudaSuccess!=cudaFree(dHistogram))
		errorexit("Error when deallocating space on the GPU");
	if (cudaSuccess!=cudaFree(dMatrix))
		errorexit("Error when deallocating space on the GPU");
}
