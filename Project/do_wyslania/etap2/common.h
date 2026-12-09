/*
Helpers shared by both versions: test data and statistics of the measurements.
*/
#ifndef COMMON_H
#define COMMON_H

#include <vector>
#include <random>
#include <climits>
#include <cmath>

// n random ints from the whole int range; fixed seed = the same data in every run and in both versions
inline std::vector<int> randomData(long long n, unsigned seed = 2026) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> dist(INT_MIN, INT_MAX);
  std::vector<int> data(n);
  for (long long i = 0; i < n; i++) data[i] = dist(gen);
  return data;
}

struct Stats {
  double mean;
  double uncertainty;   // standard uncertainty of the mean = standard deviation / sqrt(number of runs)
};

inline Stats stats(const std::vector<double> &times) {
  double n = times.size(), sum = 0, sq = 0;
  for (double t : times) sum += t;
  double mean = sum / n;
  for (double t : times) sq += (t - mean) * (t - mean);
  double deviation = n > 1 ? std::sqrt(sq / (n - 1)) : 0;
  return {mean, deviation / std::sqrt(n)};
}

#endif
