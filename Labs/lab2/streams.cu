/*
CUDA - generation of array of N elements and calculates histogram of numbers <0;MAX> - with streams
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
void calculation(int *matrix, int *histogram, int matrixSize, int startIdx, int endIdx) {
    int my_index=blockIdx.x*blockDim.x+threadIdx.x+startIdx;

    if(my_index < endIdx) {
      atomicAdd(&histogram[matrix[my_index]], 1);
    } 
}

int main(int argc,char **argv) {

  ///define number of streams
  int numberOfStreams = 4;
  cudaEvent_t start, stop;
  float milliseconds = 0;
  //define array size and allocate memory on host
  int matrixSize=10000000;
  int *hMatrix=NULL;

  //get number of chunks to operate per stream
  int chunkSize = matrixSize/numberOfStreams;
  int remainder = matrixSize % numberOfStreams;

  printf("Stream chunk is %d \n", chunkSize);
 
  //define kernel size per stream
  int threadsinblock=1024;
  
  //allocate memory for histogram - host
  int histogramSize=(MAX+1)*sizeof(int);
  int *hHistogram=(int*)malloc(histogramSize);


  //create streams
  cudaStream_t streams[numberOfStreams];
  for(int i=0;i<numberOfStreams;i++) {
      if (cudaSuccess!=cudaStreamCreate(&streams[i]))
           errorexit("Error creating stream");
    }

  //allocate memory for histogram and array on device and for array on host with cudaMallocHost
  int *dHistogram=NULL;
  int *dMatrix=NULL;



  if (cudaSuccess!=cudaMallocHost((void **) &hMatrix, matrixSize*sizeof(int)))
      errorexit("Error allocating memory on the CPU");

  //generate random numbers
  generate(hMatrix, matrixSize);

  if(DEBUG) {
    printf("Generated numbers: \n");
    for(int i=0; i<matrixSize; i++) {
      printf("%d ", hMatrix[i]);
    }
    printf("\n");
  }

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

  int offset = 0;
  //execute operation in each stream - copy chunk of data and run calculations
  for(int i=0; i<numberOfStreams; i++) {
    int streamChunk = chunkSize + (i<remainder ? 1 : 0);
    int blocksingrid=(streamChunk + threadsinblock - 1) / threadsinblock;

    int startIdx = offset;
    int endIdx = startIdx + streamChunk;
    cudaMemcpyAsync(&dMatrix[offset],&hMatrix[offset],streamChunk*sizeof(int),cudaMemcpyHostToDevice, streams[i]);      
    calculation<<<blocksingrid, threadsinblock, 0, streams[i]>>>(dMatrix, dHistogram, matrixSize, startIdx, endIdx);

    offset += streamChunk;
  }

  cudaDeviceSynchronize();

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
  
  //Free memory and destroy streams
    for(int i=0;i<numberOfStreams;i++) {
      if (cudaSuccess!=cudaStreamDestroy(*(streams+i)))
         errorexit("Error creating stream");
    }

  free(hHistogram);
  
  if (cudaSuccess!=cudaFreeHost(hMatrix))
     errorexit("Error when deallocating space on the CPU");
  if (cudaSuccess!=cudaFree(dHistogram))
    errorexit("Error when deallocating space on the GPU");
  if (cudaSuccess!=cudaFree(dMatrix))
    errorexit("Error when deallocating space on the GPU");
}
