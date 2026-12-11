// E11: special values through cub::DeviceScan float/double sums under run_to_run (CCCL 3.5 reproducible scan)
// and the default, compared with a sequential host scan. Also DeviceReduce gpu_to_gpu with n = 0 and n = 1.
#include <cub/device/device_scan.cuh>
#include <cub/device/device_reduce.cuh>
#include <cuda/std/execution>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace ex = cuda::execution;

template <class T> static bool same(T a, T b) { return (std::isnan(a) && std::isnan(b)) || memcmp(&a, &b, sizeof(T)) == 0; }

template <class T>
static void scan_case(const char* name, std::vector<T> h)
{
  const int n = (int)h.size();
  std::vector<T> ref(n); T acc = 0; for (int i = 0; i < n; i++) { ref[i] = acc; acc += h[i]; }  // exclusive, init 0
  T *d_in, *d_out; cudaMalloc(&d_in, n * sizeof(T)); cudaMalloc(&d_out, n * sizeof(T));
  cudaMemcpy(d_in, h.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  std::vector<T> a(n), b(n);
  cudaError_t e1 = cub::DeviceScan::ExclusiveSum(d_in, d_out, n, ex::require(ex::determinism::run_to_run));
  cudaMemcpy(a.data(), d_out, n * sizeof(T), cudaMemcpyDeviceToHost);
  cudaError_t e2 = cub::DeviceScan::ExclusiveSum(d_in, d_out, n);
  cudaMemcpy(b.data(), d_out, n * sizeof(T), cudaMemcpyDeviceToHost);
  int ma = 0, mb = 0, fa = -1;
  for (int i = 0; i < n; i++) { if (!same(a[i], ref[i])) { ma++; if (fa < 0) fa = i; } if (!same(b[i], ref[i])) mb++; }
  // Values can legitimately differ from a sequential scan by rounding; flag only non-finite / sign / zero mismatches
  int special_a = 0;
  for (int i = 0; i < n; i++) {
    bool ra = std::isfinite(ref[i]), ga = std::isfinite(a[i]);
    if (ra != ga || (std::isnan(ref[i]) != std::isnan(a[i])) || (ref[i] == 0 && a[i] != 0) || (std::isinf(ref[i]) && a[i] != ref[i])) special_a++;
  }
  printf("%-7s %-30s run_to_run: status %d, last %-11g special mismatches %d | default: status %d, last %-11g | sequential last %g\n",
         sizeof(T) == 4 ? "float" : "double", name, (int)e1, (double)a[n - 1], special_a, (int)e2, (double)b[n - 1], (double)ref[n - 1]);
  if (special_a && fa >= 0) printf("        first difference at %d: run_to_run %g, sequential %g\n", fa, (double)a[fa], (double)ref[fa]);
  cudaFree(d_in); cudaFree(d_out);
}

template <class T>
static void reduce_small(const char* name, std::vector<T> h)
{
  T *d_in, *d_out, r = (T)12345;
  cudaMalloc(&d_in, (h.size() + 1) * sizeof(T)); cudaMalloc(&d_out, sizeof(T));
  if (h.size()) cudaMemcpy(d_in, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(d_out, &r, sizeof(T), cudaMemcpyHostToDevice);
  cudaError_t e = cub::DeviceReduce::Sum(d_in, d_out, (int)h.size(), ex::require(ex::determinism::gpu_to_gpu));
  cudaMemcpy(&r, d_out, sizeof(T), cudaMemcpyDeviceToHost);
  printf("%-7s gpu_to_gpu Sum %-22s status %d -> %g\n", sizeof(T) == 4 ? "float" : "double", name, (int)e, (double)r);
  cudaFree(d_in); cudaFree(d_out);
}

template <class T>
static void all()
{
  const T inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN(), mx = std::numeric_limits<T>::max();
  std::vector<T> ones(100000, T(1));
  scan_case<T>("zeros x 100000", std::vector<T>(100000, T(0)));
  scan_case<T>("-0.0 x 100000", std::vector<T>(100000, T(-0.0)));
  { auto h = ones; h[500] = inf; scan_case<T>("ones with +Inf at 500", h); }
  { auto h = ones; h[500] = -inf; scan_case<T>("ones with -Inf at 500", h); }
  { auto h = ones; h[500] = nan; scan_case<T>("ones with NaN at 500", h); }
  { std::vector<T> h(100000, mx / 4); scan_case<T>("max/4 x 100000 (overflows)", h); }
  reduce_small<T>("n=0", {});
  reduce_small<T>("{0}", {T(0)});
  reduce_small<T>("{0, 0}", {T(0), T(0)});
  reduce_small<T>("{0, 1}", {T(0), T(1)});
  reduce_small<T>("{NaN}", {nan});
}

int main()
{
  printf("CCCL %d\n", CCCL_VERSION);
  all<float>();
  all<double>();
  return 0;
}
