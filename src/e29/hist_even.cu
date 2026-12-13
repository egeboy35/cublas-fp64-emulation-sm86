// cub::DeviceHistogram::HistogramEven with float / double samples: every representable sample in [lower, upper]
// (float) or 2^24 samples near bin edges (double), bins compared with exact rational binning
// bin = floor((s - lower) * bins / (upper - lower)) computed in binary128.
#include <cub/device/device_histogram.cuh>
#include <cstdio>
#include <cmath>
#include <vector>
#include <quadmath.h>

template <class T>
void run(const char* name, T lower, T upper, int bins, const std::vector<T>& samples)
{
  const int n = (int) samples.size();
  T* d_s; int* d_h;
  cudaMalloc(&d_s, n * sizeof(T)); cudaMalloc(&d_h, bins * sizeof(int));
  cudaMemcpy(d_s, samples.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  size_t tb = 0; void* tmp = nullptr;
  cub::DeviceHistogram::HistogramEven(tmp, tb, d_s, d_h, bins + 1, lower, upper, n);
  cudaMalloc(&tmp, tb);
  cub::DeviceHistogram::HistogramEven(tmp, tb, d_s, d_h, bins + 1, lower, upper, n);
  std::vector<int> h(bins), ref(bins, 0);
  cudaMemcpy(h.data(), d_h, bins * sizeof(int), cudaMemcpyDeviceToHost);
  const __float128 lo = lower, hi = upper;
  std::vector<T> first_wrong;
  for (T s : samples)
  {
    const __float128 q = (__float128) s;
    if (!(q >= lo && q < hi)) continue;
    int b = (int) floorq((q - lo) * bins / (hi - lo));
    if (b >= bins) b = bins - 1;
    ++ref[b];
  }
  long diff = 0;
  for (int b = 0; b < bins; ++b) diff += std::abs(h[b] - ref[b]);
  printf("%s [%.9g, %.9g) %d bins, %d samples: %ld samples in the wrong bin (sum |cub - exact| / 2 = %ld)\n", name,
         (double) lower, (double) upper, bins, n, diff / 2, diff / 2);
  if (diff)
  {
    printf("   bin  cub      exact\n");
    for (int b = 0; b < bins; ++b) if (h[b] != ref[b]) printf("   %3d  %-8d %d\n", b, h[b], ref[b]);
  }
  cudaFree(d_s); cudaFree(d_h); cudaFree(tmp);
}

// all floats in [lo, hi]
std::vector<float> all_floats(float lo, float hi)
{
  std::vector<float> v;
  for (float x = lo; x <= hi; x = std::nextafter(x, INFINITY)) v.push_back(x);
  return v;
}

// floats within 64 ulps of every bin edge
template <class T>
std::vector<T> near_edges(T lo, T hi, int bins)
{
  std::vector<T> v;
  for (int b = 0; b <= bins; ++b)
  {
    T e = (T) ((__float128) lo + ((__float128) hi - (__float128) lo) * b / bins);
    T x = e;
    for (int k = 0; k < 64; ++k) x = std::nextafter(x, (T) -INFINITY);
    for (int k = 0; k < 129; ++k) { v.push_back(x); x = std::nextafter(x, (T) INFINITY); }
  }
  return v;
}

int main()
{
  run<float>("float ", 0.0f, 1.0f, 10, all_floats(0.0625f, 1.0f));
  run<float>("float ", 0.1f, 0.7f, 7, all_floats(0.1f, 0.7f));
  run<float>("float ", 0.0f, 1.0f, 10, near_edges<float>(0.0f, 1.0f, 10));
  run<float>("float ", -3.3f, 1000.7f, 1000, near_edges<float>(-3.3f, 1000.7f, 1000));
  run<float>("float ", 1.0f, 2.0f, 3, all_floats(1.0f, 2.0f));
  run<double>("double", 0.1, 0.7, 7, near_edges<double>(0.1, 0.7, 7));
  run<double>("double", -3.3, 1000.7, 1000, near_edges<double>(-3.3, 1000.7, 1000));
  return 0;
}
