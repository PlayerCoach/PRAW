/*
CUDA - check if number is prime, with Unified Memory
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

    int *isPrime;

    //unified memory allocation - available for host and device
    if (cudaSuccess!=cudaMallocManaged(&isPrime,sizeof(int)))
      errorexit("Error allocating memory on the GPU");

    //no memcpy needed - host writes directly
    *isPrime = 1;

    //call to GPU - kernel execution
    checkPrime<<<blocksingrid,threadsinblock>>>(number, limit, isPrime);

    if (cudaSuccess!=cudaGetLastError())
      errorexit("Error during kernel launch");

    //device synchronization to ensure that data in memory is ready
    cudaDeviceSynchronize();

    printf("\n%lld is %s\n", number, *isPrime ? "prime" : "not prime");

    //free memory
    if (cudaSuccess!=cudaFree(isPrime))
      errorexit("Error when deallocating space on the GPU");

}
