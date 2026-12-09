/*
Merge path - the merging code shared by the OpenMP and the CUDA version.

One bottom-up merge pass merges neighbouring sorted runs of length `width`:
  [run 0][run 1] [run 2][run 3] ...  ->  [run 0+1] [run 2+3] ...

To split one pass between many threads, every thread gets an equal part of the OUTPUT.
coRank() finds with binary search where in the two input runs a given output position starts,
so each thread can merge its part independently - no synchronization inside a pass.
*/
#ifndef MERGEPATH_H
#define MERGEPATH_H

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

// In a stable merge of a[0..la) and b[0..lb): how many of the first k output elements come from a.
// Stable = on equal values elements of a go first.
HOST_DEVICE inline long long coRank(long long k, const int *a, long long la, const int *b, long long lb) {
  long long lo = k > lb ? k - lb : 0;
  long long hi = k < la ? k : la;
  while (lo < hi) {
    long long i = (lo + hi) / 2;   // try: i elements from a, k - i from b
    long long j = k - i;
    if (a[i] <= b[j - 1]) {
      lo = i + 1;                  // a[i] must come before b[j-1] -> take more from a
    } else {
      hi = i;
    }
  }
  return lo;
}

// Computes dst[outBegin, outEnd) of one merge pass over src[0, n) with runs of length `width`.
// The range can start in the middle of a merge and can cover several merges.
HOST_DEVICE inline void mergePassRange(const int *src, int *dst, long long n, long long width,
                                       long long outBegin, long long outEnd) {
  while (outBegin < outEnd) {
    long long pairStart = outBegin / (2 * width) * (2 * width);
    long long mid = pairStart + width < n ? pairStart + width : n;
    long long end = pairStart + 2 * width < n ? pairStart + 2 * width : n;
    long long stop = end < outEnd ? end : outEnd;

    const int *a = src + pairStart;
    const int *b = src + mid;
    long long la = mid - pairStart, lb = end - mid;

    long long i = coRank(outBegin - pairStart, a, la, b, lb);
    long long j = outBegin - pairStart - i;

    for (long long p = outBegin; p < stop; p++) {
      if (j >= lb || (i < la && a[i] <= b[j])) {
        dst[p] = a[i++];
      } else {
        dst[p] = b[j++];
      }
    }
    outBegin = stop;
  }
}

#endif
