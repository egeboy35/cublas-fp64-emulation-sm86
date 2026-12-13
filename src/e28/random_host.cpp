// cuda::std <random> on the host (g++): generate_canonical / uniform_real range, LCG against exact __int128 arithmetic,
// seed_seq and LCG seeding against libstdc++, philox against an independent implementation of the C++26 algorithm,
// and edge cases of a few distributions. Each check runs in a forked child so a crash or hang is reported.
#include <cuda/std/random>
#include <random>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#include <functional>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>

using u64 = unsigned long long;
using u128 = unsigned __int128;
int g_fail = 0;

void isolated(const char* name, std::function<bool(char*)> f, int seconds = 60)
{
  int fd[2]; pipe(fd);
  pid_t p = fork();
  if (p == 0)
  {
    close(fd[0]); alarm(seconds);
    char msg[512] = "";
    bool ok = f(msg);
    dprintf(fd[1], "%s %s", ok ? "PASS" : "FAIL", msg);
    _exit(0);
  }
  close(fd[1]);
  char buf[600] = {0}; read(fd[0], buf, sizeof(buf) - 1); close(fd[0]);
  int st; waitpid(p, &st, 0);
  if (WIFSIGNALED(st)) { printf("FAIL %-58s killed by signal %d (%s)\n", name, WTERMSIG(st), strsignal(WTERMSIG(st))); ++g_fail; }
  else { printf("%.4s %-58s %s\n", buf, name, buf + 5); if (strncmp(buf, "PASS", 4)) ++g_fail; }
  fflush(stdout);
}

// ---------- generate_canonical / uniform_real_distribution ----------
struct MaxGen { using result_type = uint32_t; static constexpr uint32_t min() { return 0; } static constexpr uint32_t max() { return 0xFFFFFFFFu; } uint32_t operator()() { return max(); } };
struct MaxGen64 { using result_type = uint64_t; static constexpr uint64_t min() { return 0; } static constexpr uint64_t max() { return ~0ull; } uint64_t operator()() { return max(); } };

// ---------- LCG reference ----------
template <class U, U a, U c, U m> struct RefLCG
{
  static constexpr u128 M = m == 0 ? (u128(1) << std::numeric_limits<U>::digits) : u128(m);
  U x;
  explicit RefLCG(U s = 1) { seed(s); }
  void seed(U s) { x = (u128(c) % M == 0 && u128(s) % M == 0) ? U(1) : U(u128(s) % M); }
  U operator()() { x = U((u128(a) * x + c) % M); return x; }
};

template <class U, U a, U c, U m> void lcg_case(const char* name)
{
  isolated(name, [](char* msg) {
    using E = cuda::std::linear_congruential_engine<U, a, c, m>;
    const U seeds[] = {U(1), U(0), U(12345), U(m ? m - 1 : U(~U(0))), U(m), U(m + 1), U(~U(0)), U(0x5A5A5A5Au)};
    for (U s : seeds)
    {
      E e(s); RefLCG<U, a, c, m> r(s);
      for (int i = 0; i < 2000; ++i)
      {
        U g = e(), w = r();
        if (g != w) { sprintf(msg, "seed %llu output %d: got %llu want %llu", (u64) s, i, (u64) g, (u64) w); return false; }
      }
      const u64 zs[] = {0, 1, 7, 1000, 123457};
      for (u64 z : zs)
      {
        E e2(s); RefLCG<U, a, c, m> r2(s);
        e2.discard(z); for (u64 k = 0; k < z; ++k) r2();
        U g = e2(), w = r2();
        if (g != w) { sprintf(msg, "seed %llu discard(%llu): got %llu want %llu", (u64) s, z, (u64) g, (u64) w); return false; }
      }
    }
    E d; RefLCG<U, a, c, m> rd;
    if (d() != rd()) { sprintf(msg, "default seed differs"); return false; }
    sprintf(msg, "8 seeds x 2000 outputs, discard");
    return true;
  });
}

// ---------- philox reference (C++26 [rand.eng.philox]) ----------
template <int w, int n, int r> struct RefPhilox
{
  static constexpr u64 mask = w == 64 ? ~0ull : ((1ull << w) - 1);
  u64 M[2], C[2];
  u64 X[4] = {0}, K[2] = {0}, Y[4] = {0};
  int i = n - 1;
  RefPhilox(const u64* consts, u64 s = 20111115u) { for (int k = 0; k < n / 2; ++k) { M[k] = consts[2 * k]; C[k] = consts[2 * k + 1]; } seed(s); }
  void seed(u64 s) { for (int k = 0; k < 4; ++k) X[k] = 0; K[0] = s & mask; K[1] = 0; i = n - 1; }
  static void mul(u64 a, u64 b, u64& hi, u64& lo) { u128 p = u128(a) * b; lo = u64(p) & mask; hi = u64(p >> w) & mask; }
  void block()
  {
    u64 V[4], k[2] = {K[0], K[1]}, Z[4];
    for (int j = 0; j < n; ++j) Z[j] = X[j];
    for (int q = 0; q < r; ++q)
    {
      if (n == 4) { V[0] = Z[2]; V[1] = Z[1]; V[2] = Z[0]; V[3] = Z[3]; }
      else { V[0] = Z[0]; V[1] = Z[1]; }
      for (int h = 0; h < n / 2; ++h)
      {
        u64 hi, lo; mul(V[2 * h], M[h], hi, lo);
        Z[2 * h] = hi ^ k[h] ^ V[2 * h + 1];
        Z[2 * h + 1] = lo;
      }
      for (int h = 0; h < n / 2; ++h) k[h] = (k[h] + C[h]) & mask;
    }
    for (int j = 0; j < n; ++j) Y[j] = Z[j];
  }
  void inc() { for (int j = 0; j < n; ++j) { X[j] = (X[j] + 1) & mask; if (X[j] != 0) break; } }
  u64 operator()() { if (++i == n) { block(); inc(); i = 0; } return Y[i]; }
  void set_counter(const u64* c) { for (int j = 0; j < n; ++j) X[j] = c[n - 1 - j] & mask; i = n - 1; }
};

template <class E, int w, int n, int r> void philox_case(const char* name, std::array<u64, 4> consts, u64 want10000 = 0)
{
  isolated(name, [=](char* msg) {
    // default constructed, 10000th value
    {
      E e; RefPhilox<w, n, r> ref(consts.data());
      u64 g = 0, rv = 0;
      for (int k = 0; k < 10000; ++k) { g = e(); rv = ref(); if (g != rv) { sprintf(msg, "default: output %d got %llu ref %llu", k, g, rv); return false; } }
      if (want10000 && rv != want10000) { sprintf(msg, "reference itself gives %llu for the 10000th value, standard says %llu", rv, want10000); return false; }
    }
    const u64 seeds[] = {0, 1, 12345, RefPhilox<w, n, r>::mask, ~0ull};
    for (u64 s : seeds)
    {
      E e(s); RefPhilox<w, n, r> ref(consts.data(), s);
      for (int k = 0; k < 4000; ++k) { u64 g = e(), rv = ref(); if (g != rv) { sprintf(msg, "seed %llu output %d got %llu ref %llu", s, k, g, rv); return false; } }
    }
    // set_counter near carries, then outputs and discard
    std::mt19937_64 rng(7);
    for (int t = 0; t < 200; ++t)
    {
      using RT = typename E::result_type;
      cuda::std::array<RT, n> c; u64 cr[4];
      for (int j = 0; j < n; ++j) { u64 v = (t % 3 == 0) ? RefPhilox<w, n, r>::mask : rng(); c[j] = RT(v); cr[j] = v; }
      E e(t); RefPhilox<w, n, r> ref(consts.data(), t);
      e.set_counter(c); ref.set_counter(cr);
      const u64 z = (t % 5 == 0) ? 0 : (rng() % 50000);
      e.discard(z); for (u64 k = 0; k < z; ++k) ref();
      for (int k = 0; k < 64; ++k) { u64 g = e(), rv = ref(); if (g != rv) { sprintf(msg, "set_counter case %d, discard %llu, output %d got %llu ref %llu", t, z, k, g, rv); return false; } }
    }
    sprintf(msg, "default 10000 outputs, 5 seeds, 200 set_counter+discard cases");
    return true;
  }, 120);
}

int main()
{
  // 1. generate_canonical / uniform_real_distribution must stay below 1 / b
  isolated("generate_canonical<float,24>, engine at max", [](char* msg) { MaxGen g; float v = cuda::std::generate_canonical<float, 24>(g); sprintf(msg, "result %.9g (must be < 1)", v); return v < 1.0f; });
  isolated("generate_canonical<double,53>, engine at max", [](char* msg) { MaxGen g; double v = cuda::std::generate_canonical<double, 53>(g); sprintf(msg, "result %.17g (must be < 1)", v); return v < 1.0; });
  isolated("uniform_real_distribution<float>(0,1), engine at max", [](char* msg) { MaxGen g; cuda::std::uniform_real_distribution<float> d(0, 1); float v = d(g); sprintf(msg, "result %.9g (must be < 1)", v); return v < 1.0f; });
  isolated("uniform_real_distribution<float>(1,2), engine at max", [](char* msg) { MaxGen g; cuda::std::uniform_real_distribution<float> d(1, 2); float v = d(g); sprintf(msg, "result %.9g (must be < 2)", v); return v < 2.0f; });
  isolated("generate_canonical<double,53>(64-bit engine at max)", [](char* msg) { MaxGen64 g; double v = cuda::std::generate_canonical<double, 53>(g); sprintf(msg, "result %.17g (must be < 1)", v); return v < 1.0; });
  isolated("generate_canonical<double,53>(philox4x64)", [](char* msg) { cuda::std::philox4x64 e; double v = cuda::std::generate_canonical<double, 53>(e); sprintf(msg, "result %.17g", v); return v >= 0 && v < 1.0; });
  isolated("uniform_real_distribution<double>(0,1)(philox4x64)", [](char* msg) { cuda::std::philox4x64 e; cuda::std::uniform_real_distribution<double> d(0, 1); double v = d(e); sprintf(msg, "result %.17g", v); return v >= 0 && v < 1.0; });
  isolated("generate_canonical<float,24>(philox4x32), 2^30 draws", [](char* msg) {
    cuda::std::philox4x32 e; u64 ones = 0;
    for (u64 k = 0; k < (1ull << 30); ++k) ones += cuda::std::generate_canonical<float, 24>(e) == 1.0f;
    sprintf(msg, "%llu of 2^30 results are exactly 1.0f", ones); return ones == 0; }, 600);
  isolated("uniform_real_distribution<float>(1,2)(philox4x32), 2^28 draws", [](char* msg) {
    cuda::std::philox4x32 e; cuda::std::uniform_real_distribution<float> d(1, 2); u64 bad = 0;
    for (u64 k = 0; k < (1ull << 28); ++k) bad += d(e) >= 2.0f;
    sprintf(msg, "%llu of 2^28 results are 2.0f (the open upper bound)", bad); return bad == 0; }, 600);
  isolated("std (libstdc++) uniform_real<float>(1,2)(mt19937), 2^28 draws, for comparison", [](char* msg) {
    std::mt19937 e; std::uniform_real_distribution<float> d(1, 2); u64 bad = 0;
    for (u64 k = 0; k < (1ull << 28); ++k) bad += d(e) >= 2.0f;
    sprintf(msg, "%llu of 2^28 results are 2.0f", bad); return bad == 0; }, 600);

  // 2. linear_congruential_engine against exact arithmetic
  lcg_case<uint32_t, 16807, 0, 2147483647>("LCG minstd_rand0 params (uint32)");
  lcg_case<uint32_t, 48271, 0, 2147483647>("LCG minstd_rand params (uint32)");
  lcg_case<uint32_t, 1664525, 1013904223, 0>("LCG Numerical Recipes, m = 2^32 (uint32)");
  lcg_case<uint32_t, 4294967290u, 4294967290u, 4294967291u>("LCG a = c = m-1, m = 2^32-5 (uint32)");
  lcg_case<uint32_t, 65539, 0, 2147483648u>("LCG RANDU, m = 2^31 (uint32)");
  lcg_case<uint64_t, 6364136223846793005ull, 1442695040888963407ull, 0>("LCG MMIX, m = 2^64 (uint64)");
  lcg_case<uint64_t, 0x5DEECE66Dull, 11, 1ull << 48>("LCG drand48, m = 2^48 (uint64)");
  lcg_case<uint64_t, 18446744073709551556ull, 1, 18446744073709551557ull>("LCG a = m-1, m = 2^64-59 (uint64)");
  lcg_case<uint64_t, 3, 0, 18446744073709551557ull>("LCG a = 3, c = 0, m = 2^64-59 (uint64)");
  lcg_case<uint64_t, 4611686018427387905ull, 7, 9223372036854775808ull>("LCG a = 2^62+1, m = 2^63 (uint64)");
  lcg_case<uint64_t, 999999999999999999ull, 999999999999999997ull, 1000000000000000009ull>("LCG a, c near m = 1e18+9 (uint64)");
  lcg_case<uint64_t, 2862933555777941757ull, 3037000493ull, 0>("LCG 64-bit with odd c (uint64)");
  lcg_case<uint16_t, 25173, 13849, 0>("LCG m = 2^16 (uint16)");
  lcg_case<uint16_t, 65520, 65519, 65521>("LCG a, c near m = 65521 (uint16)");
  lcg_case<uint16_t, 251, 7, 65521>("LCG small a, m = 65521 (uint16)");
  lcg_case<uint8_t, 5, 3, 0>("LCG m = 2^8 (uint8)");
  lcg_case<uint8_t, 250, 250, 251>("LCG a = c = m-1, m = 251 (uint8)");
  lcg_case<uint8_t, 17, 0, 251>("LCG c = 0, m = 251 (uint8)");
  lcg_case<uint32_t, 2147483649u, 0, 4294967291u>("LCG a = 2^31+1, m = 2^32-5, no Schrage (uint32)");
  lcg_case<uint32_t, 2147483649u, 12345, 4294967291u>("LCG a = 2^31+1, c = 12345, m = 2^32-5 (uint32)");
  lcg_case<uint64_t, 3, 1, 5000000000000000000ull>("LCG a = 3, c = 1, m = 5e18, discard path (uint64)");
  lcg_case<uint64_t, 4294967311ull, 0, 9223372036854775783ull>("LCG a = 2^32+15, m = 2^63-25 (uint64)");
  lcg_case<uint64_t, 6364136223846793005ull, 1, 1ull << 63>("LCG MMIX a, m = 2^63 (uint64)");
  lcg_case<uint64_t, 2, 0, 9223372036854775810ull>("LCG a = 2, m = 2^63+2, even m (uint64)");
  lcg_case<uint64_t, 6364136223846793005ull, 1442695040888963407ull, 18446744073709551614ull>("LCG MMIX a, c, m = 2^64-2, even m (uint64)");
  lcg_case<uint32_t, 2147483649u, 1, 4294967294u>("LCG a = 2^31+1, m = 2^32-2, even m (uint32)");

  // 3. seed_seq and LCG seeding against libstdc++
  isolated("seed_seq::generate and param against libstdc++", [](char* msg) {
    std::mt19937_64 rng(11);
    const int lens[] = {0, 1, 2, 5, 7, 40, 1000};
    const int outs[] = {0, 1, 4, 5, 7, 39, 40, 623, 624, 1000};
    for (int L : lens)
    {
      std::vector<u64> in(L); for (auto& v : in) v = rng();
      std::seed_seq s1(in.begin(), in.end());
      cuda::std::seed_seq s2(in.begin(), in.end());
      if (s1.size() != s2.size()) { sprintf(msg, "size differs for %d inputs", L); return false; }
      std::vector<uint32_t> p1(s1.size()), p2(s2.size());
      s1.param(p1.begin()); s2.param(p2.data());
      if (p1 != p2) { sprintf(msg, "param differs for %d inputs", L); return false; }
      for (int O : outs)
      {
        std::vector<uint32_t> o1(O), o2(O);
        s1.generate(o1.begin(), o1.end()); s2.generate(o2.data(), o2.data() + o2.size());
        for (int k = 0; k < O; ++k) if (o1[k] != o2[k]) { sprintf(msg, "%d inputs, %d outputs: element %d got %u want %u", L, O, k, o2[k], o1[k]); return false; }
      }
    }
    sprintf(msg, "7 input lengths x 10 output lengths");
    return true; });
  isolated("LCG seed(seed_seq) against libstdc++ (minstd, MMIX, drand48)", [](char* msg) {
    std::vector<uint32_t> in = {1, 2, 3, 0xFFFFFFFFu, 12345};
    std::seed_seq a1(in.begin(), in.end()); cuda::std::seed_seq a2(in.begin(), in.end());
    std::minstd_rand s1(a1); cuda::std::minstd_rand s2(a2);
    for (int k = 0; k < 100; ++k) if (s1() != s2()) { sprintf(msg, "minstd_rand differs at %d", k); return false; }
    std::seed_seq b1(in.begin(), in.end()); cuda::std::seed_seq b2(in.begin(), in.end());
    std::linear_congruential_engine<uint64_t, 6364136223846793005ull, 1442695040888963407ull, 0> m1(b1);
    cuda::std::linear_congruential_engine<uint64_t, 6364136223846793005ull, 1442695040888963407ull, 0> m2(b2);
    for (int k = 0; k < 100; ++k) { auto x = m1(), y = m2(); if (x != y) { sprintf(msg, "MMIX differs at %d: got %llu want %llu", k, (u64) y, (u64) x); return false; } }
    std::seed_seq c1(in.begin(), in.end()); cuda::std::seed_seq c2(in.begin(), in.end());
    std::linear_congruential_engine<uint64_t, 0x5DEECE66Dull, 11, 1ull << 48> d1(c1);
    cuda::std::linear_congruential_engine<uint64_t, 0x5DEECE66Dull, 11, 1ull << 48> d2(c2);
    for (int k = 0; k < 100; ++k) { auto x = d1(), y = d2(); if (x != y) { sprintf(msg, "drand48 differs at %d: got %llu want %llu", k, (u64) y, (u64) x); return false; } }
    sprintf(msg, "100 outputs each"); return true; });

  // 4. philox against the reference
  philox_case<cuda::std::philox4x32, 32, 4, 10>("philox4x32", {0xCD9E8D57, 0x9E3779B9, 0xD2511F53, 0xBB67AE85}, 1955073260ull);
  philox_case<cuda::std::philox4x64, 64, 4, 10>("philox4x64", {0xCA5A826395121157ull, 0x9E3779B97F4A7C15ull, 0xD2E7470EE14C6C93ull, 0xBB67AE8584CAA73Bull}, 3409172418970261260ull);
  philox_case<cuda::std::philox_engine<uint_fast32_t, 32, 2, 10, 0xD256D193, 0x9E3779B9>, 32, 2, 10>("philox2x32", {0xD256D193, 0x9E3779B9, 0, 0});
  philox_case<cuda::std::philox_engine<uint_fast64_t, 64, 2, 10, 0xD2B74407B1CE6E93ull, 0x9E3779B97F4A7C15ull>, 64, 2, 10>("philox2x64", {0xD2B74407B1CE6E93ull, 0x9E3779B97F4A7C15ull, 0, 0});
  philox_case<cuda::std::philox_engine<uint_fast32_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>, 16, 4, 10>("philox4x16 (w = 16 in a 64-bit type)", {0xCD9E, 0x9E37, 0xD251, 0xBB67});
  philox_case<cuda::std::philox_engine<uint_fast64_t, 48, 2, 7, 0xD2B74407B1CEull, 0x9E3779B97F4Aull>, 48, 2, 7>("philox2x48, 7 rounds", {0xD2B74407B1CEull, 0x9E3779B97F4Aull, 0, 0});
  philox_case<cuda::std::philox_engine<uint32_t, 32, 4, 1, 0xCD9E8D57, 0x9E3779B9, 0xD2511F53, 0xBB67AE85>, 32, 4, 1>("philox4x32, 1 round, uint32_t", {0xCD9E8D57, 0x9E3779B9, 0xD2511F53, 0xBB67AE85});
  philox_case<cuda::std::philox_engine<uint64_t, 64, 4, 20, 0xCA5A826395121157ull, 0x9E3779B97F4A7C15ull, 0xD2E7470EE14C6C93ull, 0xBB67AE8584CAA73Bull>, 64, 4, 20>("philox4x64, 20 rounds", {0xCA5A826395121157ull, 0x9E3779B97F4A7C15ull, 0xD2E7470EE14C6C93ull, 0xBB67AE8584CAA73Bull});
  philox_case<cuda::std::philox_engine<uint16_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>, 16, 4, 10>("philox4x16 in uint16_t", {0xCD9E, 0x9E37, 0xD251, 0xBB67});
  philox_case<cuda::std::philox_engine<uint8_t, 8, 2, 10, 0xD2, 0x9E>, 8, 2, 10>("philox2x8 in uint8_t", {0xD2, 0x9E, 0, 0});
  philox_case<cuda::std::philox_engine<uint8_t, 5, 4, 6, 0x1B, 0x13, 0x17, 0x0D>, 5, 4, 6>("philox4x5 in uint8_t", {0x1B, 0x13, 0x17, 0x0D});
  philox_case<cuda::std::philox_engine<uint32_t, 17, 4, 10, 0x1CD9E, 0x09E37, 0x1D251, 0x0BB67>, 17, 4, 10>("philox4x17 in uint32_t (odd w)", {0x1CD9E, 0x09E37, 0x1D251, 0x0BB67});
  philox_case<cuda::std::philox_engine<uint32_t, 31, 2, 10, 0x5256D193, 0x1E3779B9>, 31, 2, 10>("philox2x31 in uint32_t", {0x5256D193, 0x1E3779B9, 0, 0});
  philox_case<cuda::std::philox_engine<uint64_t, 33, 4, 10, 0x1CD9E8D57ull, 0x09E3779B9ull, 0x1D2511F53ull, 0x0BB67AE85ull>, 33, 4, 10>("philox4x33 in uint64_t", {0x1CD9E8D57ull, 0x09E3779B9ull, 0x1D2511F53ull, 0x0BB67AE85ull});
  philox_case<cuda::std::philox_engine<uint64_t, 63, 2, 10, 0x52B74407B1CE6E93ull, 0x1E3779B97F4A7C15ull>, 63, 2, 10>("philox2x63 in uint64_t", {0x52B74407B1CE6E93ull, 0x1E3779B97F4A7C15ull, 0, 0});
  philox_case<cuda::std::philox_engine<uint64_t, 32, 4, 10, 0xCD9E8D57, 0x9E3779B9, 0xD2511F53, 0xBB67AE85>, 32, 4, 10>("philox4x32 in uint64_t (same stream as philox4x32)", {0xCD9E8D57, 0x9E3779B9, 0xD2511F53, 0xBB67AE85}, 1955073260ull);

  // 5. distribution edge cases
  isolated("bernoulli p = 0 / p = 1", [](char* msg) { cuda::std::philox4x32 e; cuda::std::bernoulli_distribution d0(0.0), d1(1.0); for (int k = 0; k < 100000; ++k) if (d0(e) || !d1(e)) { sprintf(msg, "wrong at %d", k); return false; } return true; });
  isolated("binomial t = 10, p = 0 / p = 1 / t = 0", [](char* msg) { cuda::std::philox4x32 e; cuda::std::binomial_distribution<int> a(10, 0.0), b(10, 1.0), c(0, 0.5); for (int k = 0; k < 100000; ++k) { int x = a(e), y = b(e), z = c(e); if (x != 0 || y != 10 || z != 0) { sprintf(msg, "got %d %d %d", x, y, z); return false; } } return true; });
  isolated("geometric p = 1 gives 0", [](char* msg) { cuda::std::philox4x32 e; cuda::std::geometric_distribution<int> d(1.0); for (int k = 0; k < 100000; ++k) { int x = d(e); if (x != 0) { sprintf(msg, "got %d at %d", x, k); return false; } } return true; });
  isolated("exponential(1) with the engine at max is finite", [](char* msg) { MaxGen g; cuda::std::exponential_distribution<double> d(1.0); double v = d(g); sprintf(msg, "result %g", v); return v >= 0 && v < 1e300; });
  isolated("exponential<float>(1)(philox4x32) finite, 2^26 draws", [](char* msg) { cuda::std::philox4x32 e; cuda::std::exponential_distribution<float> d(1.0f); u64 bad = 0; for (u64 k = 0; k < (1ull << 26); ++k) { float v = d(e); bad += !(v >= 0 && v < 1e30f); } sprintf(msg, "%llu non-finite or negative results", bad); return bad == 0; }, 300);

  printf("%d failures\n", g_fail);
}
