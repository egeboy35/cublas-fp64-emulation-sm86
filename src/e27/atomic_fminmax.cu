// cuda::atomic / cuda::atomic_ref <float/double> fetch_max / fetch_min: host vs device (global and shared memory)
// for negative values, signed zeros, infinities and NaN. The reference is the documented library rule
// max = less(old, v) ? v : old, min = less(v, old) ? v : old (results compared bitwise).
#include <cuda/atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

template <class T> struct Res { T old, now; };

template <class T> __host__ __device__ Res<T> op(int which, int kind, T* mem, T init, T v)
{
  Res<T> r;
  *mem = init;
  if (kind == 0) { cuda::atomic_ref<T, cuda::thread_scope_device> a(*mem); r.old = which ? a.fetch_min(v) : a.fetch_max(v); r.now = a.load(); }
  else { cuda::atomic_ref<T, cuda::thread_scope_block> a(*mem); r.old = which ? a.fetch_min(v) : a.fetch_max(v); r.now = a.load(); }
  return r;
}

template <class T> __global__ void k(int which, const T* init, const T* v, Res<T>* g, Res<T>* s, T* gm, int n)
{
  __shared__ T sm;
  for (int i = 0; i < n; ++i)
  {
    g[i] = op<T>(which, 0, gm, init[i], v[i]);
    s[i] = op<T>(which, 1, &sm, init[i], v[i]);
  }
}

template <class T> void go(const char* name)
{
  const T inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN();
  const T vals[] = {T(-3), T(-0.5), T(-0.0), T(0.0), T(0.5), T(3), -inf, inf, nan, -nan};
  const int nv = sizeof(vals) / sizeof(vals[0]), n = nv * nv;
  T *init, *v, *gm; Res<T> *g, *s;
  cudaMallocManaged(&init, n * sizeof(T)); cudaMallocManaged(&v, n * sizeof(T)); cudaMallocManaged(&gm, sizeof(T));
  cudaMallocManaged(&g, n * sizeof(Res<T>)); cudaMallocManaged(&s, n * sizeof(Res<T>));
  for (int i = 0; i < nv; ++i) for (int j = 0; j < nv; ++j) { init[i * nv + j] = vals[i]; v[i * nv + j] = vals[j]; }
  for (int which = 0; which < 2; ++which)
  {
    k<T><<<1, 1>>>(which, init, v, g, s, gm, n);
    cudaDeviceSynchronize();
    int bad = 0;
    for (int i = 0; i < n; ++i)
    {
      T hm; Res<T> h = op<T>(which, 0, &hm, init[i], v[i]);
      const T a = init[i], b = v[i];
      const T want = which ? ((b < a) ? b : a) : ((a < b) ? b : a);
      auto same = [](T x, T y) { return std::memcmp(&x, &y, sizeof(T)) == 0 || (std::isnan(x) && std::isnan(y)); };
      const bool ok = same(h.now, want) && same(g[i].now, want) && same(s[i].now, want) && same(h.old, a) && same(g[i].old, a) && same(s[i].old, a);
      if (!ok && bad++ < 12)
        printf("%-6s %s(old=%g, v=%g): rule %g | host %g | device global %g | device shared %g\n", name, which ? "fetch_min" : "fetch_max",
               (double) a, (double) b, (double) want, (double) h.now, (double) g[i].now, (double) s[i].now);
    }
    printf("%-6s %s: %d of %d cases differ from the rule\n", name, which ? "fetch_min" : "fetch_max", bad, n);
  }
}

int main()
{
  go<float>("float");
  go<double>("double");
}
