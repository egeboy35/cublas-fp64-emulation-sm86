// cub::DeviceReduce::ArgMin / ArgMax / ArgMinMax / ArgMinLastMax: extreme values (+-inf, max(), lowest()), ties,
// and inputs longer than 2^31 (streaming partitions) through an iterator.
#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>
#include <cuda/std/limits>
#include <cstdio>
#include <vector>

using i64 = long long;

template <class T>
struct Out { T mn, mx; i64 imn, imx; };

template <class It, class T>
Out<T> run_all(It in, i64 n, bool last_max)
{
  T *dmn, *dmx; i64 *dimn, *dimx;
  cudaMalloc(&dmn, sizeof(T)); cudaMalloc(&dmx, sizeof(T)); cudaMalloc(&dimn, 8); cudaMalloc(&dimx, 8);
  void* tmp = nullptr; size_t tb = 0;
  if (last_max)
  {
    cub::DeviceReduce::ArgMinLastMax(tmp, tb, in, dmn, dimn, dmx, dimx, n);
    cudaMalloc(&tmp, tb);
    cub::DeviceReduce::ArgMinLastMax(tmp, tb, in, dmn, dimn, dmx, dimx, n);
  }
  else
  {
    cub::DeviceReduce::ArgMinMax(tmp, tb, in, dmn, dimn, dmx, dimx, n);
    cudaMalloc(&tmp, tb);
    cub::DeviceReduce::ArgMinMax(tmp, tb, in, dmn, dimn, dmx, dimx, n);
  }
  Out<T> o;
  cudaMemcpy(&o.mn, dmn, sizeof(T), cudaMemcpyDeviceToHost); cudaMemcpy(&o.mx, dmx, sizeof(T), cudaMemcpyDeviceToHost);
  cudaMemcpy(&o.imn, dimn, 8, cudaMemcpyDeviceToHost); cudaMemcpy(&o.imx, dimx, 8, cudaMemcpyDeviceToHost);
  cudaFree(tmp); cudaFree(dmn); cudaFree(dmx); cudaFree(dimn); cudaFree(dimx);
  return o;
}

template <class It, class T>
void run_single(It in, i64 n, T& mn, i64& imn, T& mx, i64& imx)
{
  T* dv; i64* di; cudaMalloc(&dv, sizeof(T)); cudaMalloc(&di, 8);
  void* tmp = nullptr; size_t tb = 0;
  cub::DeviceReduce::ArgMin(tmp, tb, in, dv, di, n); cudaMalloc(&tmp, tb);
  cub::DeviceReduce::ArgMin(tmp, tb, in, dv, di, n);
  cudaMemcpy(&mn, dv, sizeof(T), cudaMemcpyDeviceToHost); cudaMemcpy(&imn, di, 8, cudaMemcpyDeviceToHost);
  cudaFree(tmp); tmp = nullptr; tb = 0;
  cub::DeviceReduce::ArgMax(tmp, tb, in, dv, di, n); cudaMalloc(&tmp, tb);
  cub::DeviceReduce::ArgMax(tmp, tb, in, dv, di, n);
  cudaMemcpy(&mx, dv, sizeof(T), cudaMemcpyDeviceToHost); cudaMemcpy(&imx, di, 8, cudaMemcpyDeviceToHost);
  cudaFree(tmp); cudaFree(dv); cudaFree(di);
}

int bad = 0;
template <class T>
void check(const char* what, T got, T want, i64 gi, i64 wi)
{
  const bool ok = (got == want || (got != got && want != want)) && gi == wi;
  if (!ok) ++bad;
  printf("%-58s %s value %.9g (want %.9g) index %lld (want %lld)\n", what, ok ? "ok  " : "FAIL", (double) got, (double) want, gi, wi);
}

template <class T>
void constant_input(const char* name, T v, i64 n)
{
  std::vector<T> h(n, v);
  T* d; cudaMalloc(&d, n * sizeof(T)); cudaMemcpy(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  char buf[128];
  T mn, mx; i64 imn, imx;
  run_single(d, n, mn, imn, mx, imx);
  snprintf(buf, sizeof buf, "%s x%lld: ArgMin", name, n); check(buf, mn, v, imn, 0);
  snprintf(buf, sizeof buf, "%s x%lld: ArgMax", name, n); check(buf, mx, v, imx, 0);
  auto o = run_all<T*, T>(d, n, false);
  snprintf(buf, sizeof buf, "%s x%lld: ArgMinMax min", name, n); check(buf, o.mn, v, o.imn, 0);
  snprintf(buf, sizeof buf, "%s x%lld: ArgMinMax max", name, n); check(buf, o.mx, v, o.imx, 0);
  auto l = run_all<T*, T>(d, n, true);
  snprintf(buf, sizeof buf, "%s x%lld: ArgMinLastMax min", name, n); check(buf, l.mn, v, l.imn, 0);
  snprintf(buf, sizeof buf, "%s x%lld: ArgMinLastMax max", name, n); check(buf, l.mx, v, l.imx, n - 1);
  cudaFree(d);
}

// value(i): 5 everywhere, 1 at positions p1 < p2 (ties for the minimum), 9 at q1 < q2 (ties for the maximum)
struct Pattern
{
  i64 p1, p2, q1, q2;
  __host__ __device__ int operator()(i64 i) const { return (i == p1 || i == p2) ? 1 : (i == q1 || i == q2) ? 9 : 5; }
};

void big(const char* name, i64 n, Pattern p)
{
  auto it = cuda::make_transform_iterator(cuda::counting_iterator<i64>{0}, p);
  char buf[128];
  auto o = run_all<decltype(it), int>(it, n, false);
  snprintf(buf, sizeof buf, "%s ArgMinMax min", name); check(buf, o.mn, 1, o.imn, p.p1);
  snprintf(buf, sizeof buf, "%s ArgMinMax max", name); check(buf, o.mx, 9, o.imx, p.q1);
  auto l = run_all<decltype(it), int>(it, n, true);
  snprintf(buf, sizeof buf, "%s ArgMinLastMax max", name); check(buf, l.mx, 9, l.imx, p.q2);
  int mn, mx; i64 imn, imx;
  run_single(it, n, mn, imn, mx, imx);
  snprintf(buf, sizeof buf, "%s ArgMin", name); check(buf, mn, 1, imn, p.p1);
  snprintf(buf, sizeof buf, "%s ArgMax", name); check(buf, mx, 9, imx, p.q1);
}

int main()
{
  const float inf = cuda::std::numeric_limits<float>::infinity();
  for (i64 n : {1ll, 1000ll, 3000000ll})
  {
    constant_input<float>("float +inf", inf, n);
    constant_input<float>("float -inf", -inf, n);
    constant_input<float>("float max()", cuda::std::numeric_limits<float>::max(), n);
    constant_input<float>("float lowest()", cuda::std::numeric_limits<float>::lowest(), n);
    constant_input<int>("int max()", cuda::std::numeric_limits<int>::max(), n);
    constant_input<int>("int min()", cuda::std::numeric_limits<int>::min(), n);
  }
  const i64 two31 = 1ll << 31;
  big("n = 2^31 + 5, ties across 2^31:", two31 + 5, Pattern{two31 - 3, two31 + 2, two31 - 1, two31 + 4});
  big("n = 3e9, ties far apart:", 3000000000ll, Pattern{2999999990ll, 2999999999ll, 2500000000ll, 2900000000ll});
  big("n = 3e9, first at 0:", 3000000000ll, Pattern{0, 2999999999ll, 1, 2999999998ll});
  printf("%d failures\n", bad);
  return 0;
}
