// E34: cuda::std::lerp (fixed in #13122) against the C++20 guarantees and libstdc++ std::lerp, host and device.
// Guarantees for finite a, b: lerp(a, b, 0) == a, lerp(a, b, 1) == b, lerp(a, a, t) == a, t in [0, 1] gives a result
// between a and b, monotonic in t when (b - a) and the steps agree, and isfinite(t) && a == b gives a.
#include <cuda/std/cmath>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

template <class T>
__global__ void k(const T* in, T* out, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = cuda::std::lerp(in[3 * i], in[3 * i + 1], in[3 * i + 2]);
}

static std::mt19937_64 rng(61);
template <class T>
static T val(bool t)
{
  const T sp[] = {0, -0.0, 1, -1, 0.5, 2, -2, INFINITY, -INFINITY, NAN, std::numeric_limits<T>::max(), -std::numeric_limits<T>::max(),
                  std::numeric_limits<T>::denorm_min(), std::nextafter((T) 1, (T) 0), std::nextafter((T) 1, (T) 2)};
  if (rng() % 3 == 0) return sp[rng() % 15];
  const double m = 1 + (double) (rng() >> 11) / 0x1p53;
  const int e = t ? -(int) (rng() % 30) : (int) (rng() % 80) - 40;
  return (T) std::ldexp((rng() & 1) && !t ? -m : m, e) * (t && rng() % 4 == 0 ? 3 : 1);
}
static bool same(double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

template <class T>
void run(const char* tn)
{
  const int n = 1 << 21;
  std::vector<T> in(3 * n), out(n);
  for (int i = 0; i < n; ++i) in[3 * i] = val<T>(false), in[3 * i + 1] = (rng() % 8 == 0) ? in[3 * i] : val<T>(false), in[3 * i + 2] = val<T>(true);
  T *din, *dout;
  cudaMalloc(&din, in.size() * sizeof(T)), cudaMalloc(&dout, n * sizeof(T));
  cudaMemcpy(din, in.data(), in.size() * sizeof(T), cudaMemcpyHostToDevice);
  k<T><<<512, 256>>>(din, dout, n);
  cudaMemcpy(out.data(), dout, n * sizeof(T), cudaMemcpyDeviceToHost);
  cudaFree(din), cudaFree(dout);
  long g[5] = {}, vs_std = 0, vs_dev = 0;
  int gi[5] = {-1, -1, -1, -1, -1}, si = -1, di = -1;
  const char* gname[5] = {"t=0 gives a", "t=1 gives b", "a==b gives a", "t in [0,1] stays between a and b", "monotonic in t"};
  for (int i = 0; i < n; ++i)
  {
    const T a = in[3 * i], b = in[3 * i + 1], t = in[3 * i + 2];
    const T r = cuda::std::lerp(a, b, t), s = std::lerp(a, b, t);
    const bool fin = std::isfinite(a) && std::isfinite(b);
    auto fail = [&](int j) { if (g[j]++ == 0) gi[j] = i; };
    if (fin && !same(cuda::std::lerp(a, b, (T) 0), a)) fail(0);
    if (fin && !same(cuda::std::lerp(a, b, (T) 1), b)) fail(1);
    if (fin && std::isfinite(t) && !same(cuda::std::lerp(a, a, t), a)) fail(2);
    if (fin && t >= 0 && t <= 1 && std::isfinite(r) && (r < std::min(a, b) || r > std::max(a, b))) fail(3);
    if (fin && std::isfinite(t))
    {
      const T t2 = std::nextafter(t, (T) INFINITY), r2 = cuda::std::lerp(a, b, t2);
      if (std::isfinite(r2) && std::isfinite(r) && ((b > a && r2 < r) || (b < a && r2 > r))) fail(4);
    }
    if (!same(r, s) && vs_std++ == 0) si = i;
    if (!same(r, out[i]) && vs_dev++ == 0) di = i;
  }
  long tot = g[0] + g[1] + g[2] + g[3] + g[4] + vs_dev;
  printf("%s lerp<%s>: %d cases; guarantees %ld/%ld/%ld/%ld/%ld, device != host %ld, differs from libstdc++ %ld\n", tot ? "FAIL" : "ok  ", tn, n,
         g[0], g[1], g[2], g[3], g[4], vs_dev, vs_std);
  for (int j = 0; j < 5; ++j)
    if (gi[j] >= 0) printf("     %s: a=%a b=%a t=%a -> %a\n", gname[j], (double) in[3 * gi[j]], (double) in[3 * gi[j] + 1], (double) in[3 * gi[j] + 2], (double) cuda::std::lerp(in[3 * gi[j]], in[3 * gi[j] + 1], in[3 * gi[j] + 2]));
  if (si >= 0) printf("     vs libstdc++: a=%a b=%a t=%a -> %a, std %a\n", (double) in[3 * si], (double) in[3 * si + 1], (double) in[3 * si + 2], (double) cuda::std::lerp(in[3 * si], in[3 * si + 1], in[3 * si + 2]), (double) std::lerp(in[3 * si], in[3 * si + 1], in[3 * si + 2]));
  if (di >= 0) printf("     device: a=%a b=%a t=%a -> device %a host %a\n", (double) in[3 * di], (double) in[3 * di + 1], (double) in[3 * di + 2], (double) out[di], (double) cuda::std::lerp(in[3 * di], in[3 * di + 1], in[3 * di + 2]));
}

int main()
{
  printf("# CCCL %d\n", CCCL_VERSION);
  run<double>("double");
  run<float>("float");
}
