// Differential fuzzing of cuda::std::inplace_vector against std::vector (host), with a type that counts live objects
// (leaks, double destruction, use of destroyed objects).
#include <cuda/std/inplace_vector>
#include <vector>
#include <random>
#include <cstdio>
#include <cstdlib>

static long live = 0;
struct T
{
  int v;
  bool alive;
  T(int x = 0) : v(x), alive(true) { ++live; }
  T(const T& o) : v(o.v), alive(true) { check(o); ++live; }
  T(T&& o) noexcept : v(o.v), alive(true) { check(o); o.v = -1; ++live; }
  T& operator=(const T& o) { check(*this); check(o); v = o.v; return *this; }
  T& operator=(T&& o) noexcept { check(*this); check(o); v = o.v; o.v = -1; return *this; }
  ~T() { check(*this); alive = false; --live; }
  static void check(const T& t) { if (!t.alive) { printf("use of a dead object\n"); std::abort(); } }
  friend bool operator==(const T& a, const T& b) { return a.v == b.v; }
};

template <class E, size_t N>
struct Fuzz
{
  using IV = cuda::std::inplace_vector<E, N>;
  std::mt19937 rng;
  long steps = 0;
  explicit Fuzz(unsigned s) : rng(s) {}
  int r(int n) { return n <= 0 ? 0 : (int) (rng() % n); }
  bool same(const IV& a, const std::vector<int>& b)
  {
    if (a.size() != b.size() || a.empty() != b.empty() || a.begin() + a.size() != a.end()) return false;
    for (size_t i = 0; i < b.size(); ++i) if (!(a[i] == E(b[i]))) return false;
    return true;
  }
  void fail(const char* op, const IV& a, const std::vector<int>& b)
  {
    printf("MISMATCH N=%zu after %s (step %ld): got [", N, op, steps);
    for (auto& x : a) printf("%d ", x.v);
    printf("] want [");
    for (int x : b) printf("%d ", x);
    printf("]\n");
    std::exit(1);
  }
  void run(int iters)
  {
    IV a;
    std::vector<int> b;
    for (int it = 0; it < iters; ++it, ++steps)
    {
      const int op = r(20), sz = (int) b.size(), room = (int) N - sz, val = r(1000);
      const char* name = "";
      switch (op)
      {
        case 0: name = "push_back"; if (room) { a.push_back(E(val)); b.push_back(val); } break;
        case 1: name = "emplace_back"; if (room) { a.emplace_back(val); b.push_back(val); } break;
        case 2: name = "pop_back"; if (sz) { a.pop_back(); b.pop_back(); } break;
        case 3: { name = "try_push_back"; auto p = a.try_push_back(E(val)); if (room) { b.push_back(val); if (!p || !(*p == E(val))) fail(name, a, b); } else if (p) fail(name, a, b); } break;
        case 4: { name = "insert(pos, v)"; if (room) { int p = r(sz + 1); auto ret = a.insert(a.begin() + p, E(val)); b.insert(b.begin() + p, val); if (ret != a.begin() + p) fail(name, a, b); } } break;
        case 5: { name = "insert(pos, n, v)"; int n = r(room + 1), p = r(sz + 1); auto ret = a.insert(a.begin() + p, (size_t) n, E(val)); b.insert(b.begin() + p, n, val); if (ret != a.begin() + p) fail(name, a, b); } break;
        case 6: { name = "insert(pos, first, last)"; int n = r(room + 1); std::vector<E> src; for (int k = 0; k < n; ++k) src.push_back(E(val + k)); int p = r(sz + 1); auto ret = a.insert(a.begin() + p, src.begin(), src.end()); for (int k = 0; k < n; ++k) b.insert(b.begin() + p + k, val + k); if (ret != a.begin() + p) fail(name, a, b); } break;
        case 7: { name = "emplace(pos)"; if (room) { int p = r(sz + 1); a.emplace(a.begin() + p, val); b.insert(b.begin() + p, val); } } break;
        case 8: { name = "erase(pos)"; if (sz) { int p = r(sz); auto ret = a.erase(a.begin() + p); b.erase(b.begin() + p); if (ret != a.begin() + p) fail(name, a, b); } } break;
        case 9: { name = "erase(first, last)"; int f = r(sz + 1), l = f + r(sz - f + 1); auto ret = a.erase(a.begin() + f, a.begin() + l); b.erase(b.begin() + f, b.begin() + l); if (ret != a.begin() + f) fail(name, a, b); } break;
        case 10: { name = "resize(n)"; int n = r(N + 1); a.resize(n); b.resize(n, 0); } break;
        case 11: { name = "resize(n, v)"; int n = r(N + 1); a.resize(n, E(val)); b.resize(n, val); } break;
        case 12: { name = "assign(n, v)"; int n = r(N + 1); a.assign((size_t) n, E(val)); b.assign(n, val); } break;
        case 13: { name = "assign(first, last)"; int n = r(N + 1); std::vector<E> src; for (int k = 0; k < n; ++k) src.push_back(E(val + k)); a.assign(src.begin(), src.end()); b.clear(); for (int k = 0; k < n; ++k) b.push_back(val + k); } break;
        case 14: { name = "copy / copy assign"; IV c(a); IV d; d = c; if (!same(c, b) || !same(d, b)) fail(name, d, b); IV e2; for (int k = 0; k < r(N + 1); ++k) e2.push_back(E(k)); e2 = c; if (!same(e2, b)) fail("copy assign over nonempty", e2, b); a = d; } break;
        case 15: { name = "move / move assign"; IV c(std::move(a)); IV d; for (int k = 0; k < r(N + 1); ++k) d.push_back(E(k)); d = std::move(c); a = std::move(d); } break;
        case 16: { name = "swap"; IV c; int n = r(N + 1); std::vector<int> bc; for (int k = 0; k < n; ++k) { c.push_back(E(k)); bc.push_back(k); } a.swap(c); b.swap(bc); if (!same(c, bc)) fail("swap (other)", c, bc); } break;
        case 17: { name = "insert(pos, ilist)"; if (room >= 3) { int p = r(sz + 1); a.insert(a.begin() + p, {E(val), E(val + 1), E(val + 2)}); b.insert(b.begin() + p, {val, val + 1, val + 2}); } } break;
        case 18: { name = "insert(pos, element of itself)"; if (room && sz) { int p = r(sz + 1), q = r(sz); int copy = a[q].v; a.insert(a.begin() + p, a[q]); b.insert(b.begin() + p, copy); } } break;
        case 19: { name = "clear"; if (r(8) == 0) { a.clear(); b.clear(); } } break;
      }
      if (!same(a, b)) fail(name, a, b);
    }
  }
};

int main()
{
  for (unsigned s = 0; s < 300; ++s)
  {
    Fuzz<T, 8>(s).run(2000);
    Fuzz<T, 1>(s).run(200);
    Fuzz<T, 33>(s).run(2000);
  }
  printf("no mismatch; live objects after all runs = %ld (expected 0)\n", live);
  return 0;
}
