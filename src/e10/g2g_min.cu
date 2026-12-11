// Minimal reproducer: cub::DeviceReduce::Sum with determinism::gpu_to_gpu returns wrong results for
// infinities, signed zeros, and sums that overflow or cancel near the top of the range.
// Each case is also run with run_to_run (the default) for comparison.
#include <cub/device/device_reduce.cuh>
#include <cuda/std/execution>
#include <cstdio>
#include <limits>
#include <vector>

template <class T>
static void sum(const char* name, std::vector<T> h, const char* expected)
{
  T *d_in, *d_out, g2g, r2r;
  cudaMalloc(&d_in, h.size() * sizeof(T)); cudaMalloc(&d_out, sizeof(T));
  cudaMemcpy(d_in, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  cudaError_t e1 = cub::DeviceReduce::Sum(d_in, d_out, (int)h.size(),
                     cuda::execution::require(cuda::execution::determinism::gpu_to_gpu));
  cudaMemcpy(&g2g, d_out, sizeof(T), cudaMemcpyDeviceToHost);
  cudaError_t e2 = cub::DeviceReduce::Sum(d_in, d_out, (int)h.size(),
                     cuda::execution::require(cuda::execution::determinism::run_to_run));
  cudaMemcpy(&r2r, d_out, sizeof(T), cudaMemcpyDeviceToHost);
  printf("%-7s %-34s expected %-10s gpu_to_gpu %-14.6g run_to_run %-14.6g %s\n", sizeof(T) == 4 ? "float" : "double",
         name, expected, (double)g2g, (double)r2r, (e1 || e2) ? "(error status)" : "");
  cudaFree(d_in); cudaFree(d_out);
}

template <class T>
static void cases()
{
  const T inf = std::numeric_limits<T>::infinity(), mx = std::numeric_limits<T>::max();
  sum<T>("{1, +inf}", {T(1), inf}, "+inf");
  sum<T>("{+inf}", {inf}, "+inf");
  sum<T>("{1, -inf}", {T(1), -inf}, "-inf");
  sum<T>("{+0.0} x 1000", std::vector<T>(1000, T(0)), "0");
  sum<T>("{-0.0} x 1000", std::vector<T>(1000, T(-0.0)), "-0");
  sum<T>("{-0.0}", {T(-0.0)}, "-0");
  sum<T>("{1, -1}", {T(1), T(-1)}, "0");
  sum<T>("{max, max, -max}", {mx, mx, -mx}, "max");
  sum<T>("{max/2, max/2, max/2} (overflows)", {mx / 2, mx / 2, mx / 2}, "+inf");
  sum<T>("{max, -max, 1}", {mx, -mx, T(1)}, "1");
}

int main()
{
  printf("CCCL %d\n", CCCL_VERSION);
  cases<float>();
  cases<double>();
  return 0;
}
