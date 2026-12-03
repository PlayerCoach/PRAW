/*
CUDA - check if number is prime, without Unified Memory
every thread checks one divisor from range <2;sqrt(number)>
*/
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

__host__
void errorexit(const char *s) {
    printf("\n%s",s);
    exit(EXIT_FAILURE);
}

__global__
void checkPrime(long long number, long long limit, int *isPrime) {
    long long divisor = (long long)blockIdx.x*blockDim.x + threadIdx.x + 2;
    if (divisor <= limit && number % divisor == 0) {
        *isPrime = 0;
    }
}


int main(int argc,char **argv) {

    long long number;
    printf("Enter number: \n");
    scanf("%lld", &number);

    if (number < 2) {
        printf("\n%lld is not prime\n", number);
        return 0;
    }

    long long limit = (long long)sqrt((double)number);
    int threadsinblock=1024;
    int blocksingrid=limit/threadsinblock + 1;

    //memory allocation on host
    int hIsPrime = 1;

    int *dIsPrime=NULL;

    //device memory allocation (GPU)
    if (cudaSuccess!=cudaMalloc((void **)&dIsPrime,sizeof(int)))
      errorexit("Error allocating memory on the GPU");

    //copy initial value (1 = prime) to GPU
    if (cudaSuccess!=cudaMemcpy(dIsPrime,&hIsPrime,sizeof(int),cudaMemcpyHostToDevice))
       errorexit("Error copying data to GPU");

    //call to GPU - kernel execution
    checkPrime<<<blocksingrid,threadsinblock>>>(number, limit, dIsPrime);

    if (cudaSuccess!=cudaGetLastError())
      errorexit("Error during kernel launch");

    //getting result from GPU to host memory
    if (cudaSuccess!=cudaMemcpy(&hIsPrime,dIsPrime,sizeof(int),cudaMemcpyDeviceToHost))
       errorexit("Error copying results");

    printf("\n%lld is %s\n", number, hIsPrime ? "prime" : "not prime");

    //free memory
    if (cudaSuccess!=cudaFree(dIsPrime))
      errorexit("Error when deallocating space on the GPU");

}
