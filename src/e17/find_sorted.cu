// E17: cub::DeviceFind::LowerBoundSortedValues / UpperBoundSortedValues (new in CCCL 3.5) against std::lower_bound /
// std::upper_bound and against the older binary-search DeviceFind::LowerBound / UpperBound.
#include <cub/device/device_find.cuh>
#include <cuda/iterator>
#include <cuda/std/functional>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#define CK(x)                                                                                    \
  do                                                                                             \
  {                                                                                              \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess)                                                                       \
    {                                                                                            \
      printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__);                    \
      exit(1);                                                                                   \
    }                                                                                            \
  } while (0)

static int g_fail = 0, g_cases = 0;
static std::mt19937_64 rng(12345);

struct Greater
{
  template <class T>
  __host__ __device__ bool operator()(const T& a, const T& b) const { return a > b; }
};

// mode selects the shape of range and values
template <class T>
void make_data(int mode, size_t n, size_t m, std::vector<T>& r, std::vector<T>& v)
{
  r.resize(n); v.resize(m);
  auto U = [&](long long lo, long long hi) { return (T) (lo + (long long) (rng() % (unsigned long long) (hi - lo + 1))); };
  switch (mode)
  {
    case 0: for (auto& x : r) x = U(0, 50); for (auto& x : v) x = U(-5, 55); break;            // heavy duplicates
    case 1: for (auto& x : r) x = U(0, 1000000000); for (auto& x : v) x = U(-10, 1000000010); break; // mostly unique
    case 2: for (auto& x : r) x = U(100, 200); for (auto& x : v) x = U(-50, 99); break;        // all values below
    case 3: for (auto& x : r) x = U(100, 200); for (auto& x : v) x = U(201, 400); break;       // all values above
    case 4: for (auto& x : r) x = (T) 7; for (auto& x : v) x = U(6, 8); break;                 // constant range
    case 5: for (auto& x : r) x = U(0, 100); for (auto& x : v) x = (T) 50; break;              // constant values
    case 6: for (size_t i = 0; i < n; ++i) r[i] = (T) (i % 3); for (auto& x : v) x = U(-1, 3); break; // 3 runs
    case 7: for (auto& x : r) x = U(0, 30); v = r; v.resize(m, (T) 15); break;                  // values from range
    case 8: for (size_t i = 0; i < n; ++i) r[i] = (T) (2 * i); for (size_t i = 0; i < m; ++i) v[i] = (T) (2 * (i % (n + 1)) - 1); break; // interleaved
    default: break;
  }
}

template <class T, class OffR, class OffV, class Out, class Comp>
void run_case(const char* tname, int mode, size_t n, size_t m, Comp comp, bool use_env)
{
  std::vector<T> r, v;
  make_data<T>(mode, n, m, r, v);
  std::sort(r.begin(), r.end(), comp);
  std::sort(v.begin(), v.end(), comp);
  T *dr, *dv; Out *dlo, *dup, *dlo_ref, *dup_ref;
  CK(cudaMalloc(&dr, std::max<size_t>(n, 1) * sizeof(T)));
  CK(cudaMalloc(&dv, std::max<size_t>(m, 1) * sizeof(T)));
  CK(cudaMalloc(&dlo, std::max<size_t>(m, 1) * sizeof(Out)));
  CK(cudaMalloc(&dup, std::max<size_t>(m, 1) * sizeof(Out)));
  CK(cudaMalloc(&dlo_ref, std::max<size_t>(m, 1) * sizeof(Out)));
  CK(cudaMalloc(&dup_ref, std::max<size_t>(m, 1) * sizeof(Out)));
  if (n) CK(cudaMemcpy(dr, r.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  if (m) CK(cudaMemcpy(dv, v.data(), m * sizeof(T), cudaMemcpyHostToDevice));
  CK(cudaMemset(dlo, 0xEE, std::max<size_t>(m, 1) * sizeof(Out)));
  CK(cudaMemset(dup, 0xEE, std::max<size_t>(m, 1) * sizeof(Out)));
  cudaError_t e1, e2, e3, e4;
  if (use_env)
  {
    e1 = cub::DeviceFind::LowerBoundSortedValues(dr, (OffR) n, dv, (OffV) m, dlo, comp);
    e2 = cub::DeviceFind::UpperBoundSortedValues(dr, (OffR) n, dv, (OffV) m, dup, comp);
  }
  else
  {
    size_t b1 = 0, b2 = 0; void* t = nullptr;
    e1 = cub::DeviceFind::LowerBoundSortedValues(nullptr, b1, dr, (OffR) n, dv, (OffV) m, dlo, comp);
    e2 = cub::DeviceFind::UpperBoundSortedValues(nullptr, b2, dr, (OffR) n, dv, (OffV) m, dup, comp);
    CK(cudaMalloc(&t, std::max<size_t>(std::max(b1, b2), 1)));
    if (e1 == cudaSuccess) e1 = cub::DeviceFind::LowerBoundSortedValues(t, b1, dr, (OffR) n, dv, (OffV) m, dlo, comp);
    if (e2 == cudaSuccess) e2 = cub::DeviceFind::UpperBoundSortedValues(t, b2, dr, (OffR) n, dv, (OffV) m, dup, comp);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(t));
  }
  {
    size_t b1 = 0, b2 = 0; void* t = nullptr;
    e3 = cub::DeviceFind::LowerBound(nullptr, b1, dr, (OffR) n, dv, (OffV) m, dlo_ref, comp);
    e4 = cub::DeviceFind::UpperBound(nullptr, b2, dr, (OffR) n, dv, (OffV) m, dup_ref, comp);
    CK(cudaMalloc(&t, std::max<size_t>(std::max(b1, b2), 1)));
    if (e3 == cudaSuccess) e3 = cub::DeviceFind::LowerBound(t, b1, dr, (OffR) n, dv, (OffV) m, dlo_ref, comp);
    if (e4 == cudaSuccess) e4 = cub::DeviceFind::UpperBound(t, b2, dr, (OffR) n, dv, (OffV) m, dup_ref, comp);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(t));
  }
  CK(cudaDeviceSynchronize());
  std::vector<Out> lo(m), up(m), lo2(m), up2(m);
  if (m)
  {
    CK(cudaMemcpy(lo.data(), dlo, m * sizeof(Out), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(up.data(), dup, m * sizeof(Out), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(lo2.data(), dlo_ref, m * sizeof(Out), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(up2.data(), dup_ref, m * sizeof(Out), cudaMemcpyDeviceToHost));
  }
  size_t bad_lo = 0, bad_up = 0, bad_old = 0, first = (size_t) -1;
  for (size_t i = 0; i < m; ++i)
  {
    const Out el = (Out) (std::lower_bound(r.begin(), r.end(), v[i], comp) - r.begin());
    const Out eu = (Out) (std::upper_bound(r.begin(), r.end(), v[i], comp) - r.begin());
    if (lo[i] != el) { if (!bad_lo && !bad_up) first = i; ++bad_lo; }
    if (up[i] != eu) { if (!bad_lo && !bad_up) first = i; ++bad_up; }
    if (lo2[i] != el || up2[i] != eu) ++bad_old;
  }
  ++g_cases;
  const bool ok = !bad_lo && !bad_up && e1 == cudaSuccess && e2 == cudaSuccess;
  if (!ok) ++g_fail;
  if (!ok || n * m > 1000000000ULL)
  {
    printf("%s %-7s mode %d n=%-9zu m=%-9zu %s lower %zu wrong, upper %zu wrong, old LowerBound/UpperBound %zu wrong, err %d/%d/%d/%d",
           ok ? "ok  " : "FAIL", tname, mode, n, m, use_env ? "env " : "2pha", bad_lo, bad_up, bad_old, e1, e2, e3, e4);
    if (first != (size_t) -1)
    {
      const size_t i = first;
      printf("; first i=%zu value=%lld got lo=%lld up=%lld expected lo=%lld up=%lld", i, (long long) v[i], (long long) lo[i],
             (long long) up[i], (long long) (std::lower_bound(r.begin(), r.end(), v[i], comp) - r.begin()),
             (long long) (std::upper_bound(r.begin(), r.end(), v[i], comp) - r.begin()));
    }
    printf("\n");
    fflush(stdout);
  }
  CK(cudaFree(dr)); CK(cudaFree(dv)); CK(cudaFree(dlo)); CK(cudaFree(dup)); CK(cudaFree(dlo_ref)); CK(cudaFree(dup_ref));
}

int main()
{
  const size_t sizes[] = {0, 1, 2, 3, 5, 31, 32, 33, 127, 128, 129, 1000, 4095, 4096, 4097, 65537, 1000003};
  for (int mode = 0; mode <= 8; ++mode)
  {
    for (size_t n : sizes)
    {
      for (size_t m : sizes)
      {
        run_case<int, int, int, int>("int", mode, n, m, cuda::std::less<>{}, false);
        run_case<int, int, int, int>("int", mode, n, m, cuda::std::less<>{}, true);
      }
    }
    printf("mode %d done, %d cases, %d failing\n", mode, g_cases, g_fail);
    fflush(stdout);
  }
  printf("== other types, offsets and comparators\n");
  for (int mode = 0; mode <= 8; ++mode)
  {
    for (size_t n : {(size_t) 0, (size_t) 1, (size_t) 777, (size_t) 100003, (size_t) 3000017})
    {
      for (size_t m : {(size_t) 0, (size_t) 1, (size_t) 999, (size_t) 200009, (size_t) 3000017})
      {
        run_case<long long, size_t, int, unsigned long long>("int64", mode, n, m, cuda::std::less<>{}, false);
        run_case<double, int, size_t, long long>("double", mode, n, m, cuda::std::less<>{}, true);
        run_case<float, unsigned, unsigned, unsigned>("float", mode, n, m, cuda::std::less<>{}, false);
        run_case<int, int, int, int>("int>", mode, n, m, Greater{}, false);
        run_case<unsigned char, int, int, int>("uint8", mode, n, m, cuda::std::less<>{}, true);
        run_case<short, long long, long long, int>("int16", mode, n, m, cuda::std::less<>{}, false);
      }
    }
  }
  printf("== large\n");
  run_case<int, size_t, size_t, long long>("int", 1, 40000000, 40000000, cuda::std::less<>{}, false);
  run_case<int, size_t, size_t, long long>("int", 0, 40000000, 1000, cuda::std::less<>{}, false);
  run_case<int, size_t, size_t, long long>("int", 0, 1000, 40000000, cuda::std::less<>{}, false);
  printf("# %d cases, %d failing\n", g_cases, g_fail);
  return 0;
}
