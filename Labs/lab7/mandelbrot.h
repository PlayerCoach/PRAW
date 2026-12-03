/*
Mandelbrot set - the same function is used by CPU (OpenMP) and GPU (CUDA)
*/
#ifndef MANDELBROT_H
#define MANDELBROT_H

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

#define WIDTH 2048
#define HEIGHT 2048
#define MAX_ITER 2000

// number of iterations before point (px, py) escapes - bigger number = closer to the set
static HOST_DEVICE int mandelbrot(int px, int py) {
  double cx = -2.0 + px * 3.0 / WIDTH;    // x in <-2; 1>
  double cy = -1.5 + py * 3.0 / HEIGHT;   // y in <-1.5; 1.5>
  double x = 0, y = 0;
  int i = 0;
  while (x * x + y * y <= 4.0 && i < MAX_ITER) {
    double xNew = x * x - y * y + cx;
    y = 2 * x * y + cy;
    x = xNew;
    i++;
  }
  return i;
}

#endif
