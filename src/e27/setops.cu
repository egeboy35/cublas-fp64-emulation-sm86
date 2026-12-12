// thrust::set_union / set_intersection / set_difference / set_symmetric_difference (keys and _by_key) against
// std::set_* on the host. Values are unique ids, so the test also checks WHICH duplicates are emitted (the std
// semantics: union = all m from A then the last max(n-m,0) from B, intersection = first min(m,n) from A, difference =
// last max(m-n,0) from A, symmetric difference = last |m-n| from the larger side). Keys are compared bitwise (-0.0f).
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/set_operations.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct Less { template <class T> __host__ __device__ bool operator()(const T& a, const T& b) const { return a < b; } };
struct Greater { template <class T> __host__ __device__ bool operator()(const T& a, const T& b) const { return b < a; } };
using V = int64_t;
const char* opn[] = {"union", "intersection", "difference", "symmetric_difference"};
long g_runs = 0, g_fail = 0;

template <class K, class C>
void ref(int op, const std::vector<K>& a, const std::vector<V>& va, const std::vector<K>& b, const std::vector<V>& vb, C c,
         std::vector<K>& rk, std::vector<V>& rv)
{
  using P = std::pair<K, V>;
  std::vector<P> pa(a.size()), pb(b.size()), r;
  for (size_t i = 0; i < a.size(); ++i) pa[i] = {a[i], va[i]};
  for (size_t i = 0; i < b.size(); ++i) pb[i] = {b[i], vb[i]};
  auto pc = [&](const P& x, const P& y) { return c(x.first, y.first); };
  auto out = std::back_inserter(r);
  switch (op)
  {
    case 0: std::set_union(pa.begin(), pa.end(), pb.begin(), pb.end(), out, pc); break;
    case 1: std::set_intersection(pa.begin(), pa.end(), pb.begin(), pb.end(), out, pc); break;
    case 2: std::set_difference(pa.begin(), pa.end(), pb.begin(), pb.end(), out, pc); break;
    default: std::set_symmetric_difference(pa.begin(), pa.end(), pb.begin(), pb.end(), out, pc); break;
  }
  rk.resize(r.size()); rv.resize(r.size());
  for (size_t i = 0; i < r.size(); ++i) { rk[i] = r[i].first; rv[i] = r[i].second; }
}

template <class K, class C>
void run(const char* tname, const char* cname, int op, bool by_key, size_t n1, size_t n2, uint64_t range, C c, uint64_t seed)
{
  std::mt19937_64 rng(seed);
  auto gen = [&](size_t n) {
    std::vector<K> v(n);
    for (auto& x : v)
    {
      uint64_t r = rng() % range;
      x = (K) r;
      if constexpr (std::is_floating_point_v<K>) if (r == 0 && (rng() & 1)) x = (K) -0.0;
    }
    std::stable_sort(v.begin(), v.end(), c);
    return v;
  };
  std::vector<K> a = gen(n1), b = gen(n2);
  std::vector<V> va(n1), vb(n2);
  for (size_t i = 0; i < n1; ++i) va[i] = (V) i;
  for (size_t i = 0; i < n2; ++i) vb[i] = (V) 1000000000000ll + (V) i;
  std::vector<K> rk; std::vector<V> rv;
  ref(op, a, va, b, vb, c, rk, rv);

  thrust::device_vector<K> da(a.begin(), a.end()), db(b.begin(), b.end()), dk(n1 + n2 + 1);
  thrust::device_vector<V> dva(va.begin(), va.end()), dvb(vb.begin(), vb.end()), dv(n1 + n2 + 1);
  size_t m = 0;
  if (!by_key)
  {
    typename thrust::device_vector<K>::iterator e;
    switch (op)
    {
      case 0: e = thrust::set_union(thrust::device, da.begin(), da.end(), db.begin(), db.end(), dk.begin(), c); break;
      case 1: e = thrust::set_intersection(thrust::device, da.begin(), da.end(), db.begin(), db.end(), dk.begin(), c); break;
      case 2: e = thrust::set_difference(thrust::device, da.begin(), da.end(), db.begin(), db.end(), dk.begin(), c); break;
      default: e = thrust::set_symmetric_difference(thrust::device, da.begin(), da.end(), db.begin(), db.end(), dk.begin(), c); break;
    }
    m = e - dk.begin();
  }
  else
  {
    auto fin = [&](auto e) {
      m = e.first - dk.begin();
      if ((size_t) (e.second - dv.begin()) != m) printf("  value end differs from key end\n");
    };
    switch (op)
    {
      case 0: fin(thrust::set_union_by_key(thrust::device, da.begin(), da.end(), db.begin(), db.end(), dva.begin(), dvb.begin(), dk.begin(), dv.begin(), c)); break;
      case 1: fin(thrust::set_intersection_by_key(thrust::device, da.begin(), da.end(), db.begin(), db.end(), dva.begin(), dk.begin(), dv.begin(), c)); break;
      case 2: fin(thrust::set_difference_by_key(thrust::device, da.begin(), da.end(), db.begin(), db.end(), dva.begin(), dvb.begin(), dk.begin(), dv.begin(), c)); break;
      default: fin(thrust::set_symmetric_difference_by_key(thrust::device, da.begin(), da.end(), db.begin(), db.end(), dva.begin(), dvb.begin(), dk.begin(), dv.begin(), c)); break;
    }
  }
  cudaError_t err = cudaDeviceSynchronize();
  std::vector<K> gk(m); std::vector<V> gv(m);
  if (m) { thrust::copy(dk.begin(), dk.begin() + m, gk.begin()); if (by_key) thrust::copy(dv.begin(), dv.begin() + m, gv.begin()); }
  ++g_runs;
  bool ok = err == cudaSuccess && m == rk.size();
  size_t bad = (size_t) -1;
  for (size_t i = 0; ok && i < m; ++i)
  {
    if (std::memcmp(&gk[i], &rk[i], sizeof(K)) || (by_key && gv[i] != rv[i])) { ok = false; bad = i; }
  }
  if (!ok)
  {
    ++g_fail;
    if (g_fail <= 40)
    {
      printf("FAIL %-6s %-7s %-21s %-6s n1=%zu n2=%zu range=%llu: len got=%zu want=%zu err=%s", tname, cname, opn[op],
             by_key ? "by_key" : "keys", n1, n2, (unsigned long long) range, m, rk.size(), cudaGetErrorString(err));
      if (bad != (size_t) -1)
        printf(" first diff at %zu: got key %g val %lld, want key %g val %lld", bad, (double) gk[bad], (long long) (by_key ? gv[bad] : 0),
               (double) rk[bad], (long long) (by_key ? rv[bad] : 0));
      printf("\n");
    }
  }
}

template <class K> void run_type(const char* tname, uint64_t maxrange)
{
  struct Cfg { size_t n1, n2; uint64_t range; };
  const Cfg cfgs[] = {{0, 0, 10}, {0, 5, 10}, {5, 0, 10}, {1, 1, 1}, {7, 3, 3}, {100, 100, 5}, {1000, 1000, 1},
                      {1000, 10, 2}, {10, 1000, 2}, {1234, 5678, 50}, {100000, 100000, 1000}, {100000, 100, 3},
                      {100, 100000, 3}, {1 << 20, 1 << 20, 1 << 18}, {1 << 20, (1 << 20) + 17, 4}, {2000000, 1500000, 1},
                      {3000000, 10, 7}, {777777, 777777, 1ull << 40}, {65536, 65536, 2}, {4097, 4095, 16}};
  for (int cmp = 0; cmp < 2; ++cmp)
    for (int op = 0; op < 4; ++op)
      for (int bk = 0; bk < 2; ++bk)
        for (const Cfg& c : cfgs)
        {
          uint64_t r = std::min<uint64_t>(c.range, maxrange);
          uint64_t seed = c.n1 * 31 + c.n2 * 7 + op * 1009 + bk * 17 + cmp * 3;
          if (cmp == 0) run<K>(tname, "less", op, bk, c.n1, c.n2, r, Less{}, seed);
          else run<K>(tname, "greater", op, bk, c.n1, c.n2, r, Greater{}, seed);
        }
  printf("%-6s done: runs=%ld fails=%ld\n", tname, g_runs, g_fail);
  fflush(stdout);
}

int main()
{
  run_type<int>("int32", 1ull << 31);
  run_type<uint8_t>("uint8", 256);
  run_type<float>("float", 1ull << 24);
  run_type<int64_t>("int64", 1ull << 62);
  run_type<double>("double", 1ull << 53);
  printf("total runs=%ld fails=%ld\n", g_runs, g_fail);
}
