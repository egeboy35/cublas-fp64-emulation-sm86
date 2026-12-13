// Prints the 10000th output of default-seeded philox engines with custom word sizes,
// computed by an independent reference of C++26 [rand.eng.philox] using exact 128-bit products.
// Also checks the 10000th values the standard gives for philox4x32 / philox4x64.
#include <cstdint>
#include <cstdio>
typedef unsigned long long u64;
typedef unsigned __int128 u128;

template <int w, int n, int r> struct RefPhilox
{
  static constexpr u64 mask = w == 64 ? ~0ull : ((1ull << w) - 1);
  u64 M[2], C[2];
  u64 X[4] = {0}, K[2] = {0}, Y[4] = {0};
  int i = n - 1;
  RefPhilox(const u64* consts, u64 s = 20111115u) { for (int k = 0; k < n / 2; ++k) { M[k] = consts[2 * k]; C[k] = consts[2 * k + 1]; } K[0] = s & mask; }
  static void mul(u64 a, u64 b, u64& hi, u64& lo) { u128 p = u128(a) * b; lo = u64(p) & mask; hi = u64(p >> w) & mask; }
  void block()
  {
    u64 V[4], k[2] = {K[0], K[1]}, Z[4];
    for (int j = 0; j < n; ++j) Z[j] = X[j];
    for (int q = 0; q < r; ++q)
    {
      if (n == 4) { V[0] = Z[2]; V[1] = Z[1]; V[2] = Z[0]; V[3] = Z[3]; }
      else { V[0] = Z[0]; V[1] = Z[1]; }
      for (int h = 0; h < n / 2; ++h) { u64 hi, lo; mul(V[2 * h], M[h], hi, lo); Z[2 * h] = hi ^ k[h] ^ V[2 * h + 1]; Z[2 * h + 1] = lo; }
      for (int h = 0; h < n / 2; ++h) k[h] = (k[h] + C[h]) & mask;
    }
    for (int j = 0; j < n; ++j) Y[j] = Z[j];
  }
  void inc() { for (int j = 0; j < n; ++j) { X[j] = (X[j] + 1) & mask; if (X[j] != 0) break; } }
  u64 operator()() { if (++i == n) { block(); inc(); i = 0; } return Y[i]; }
};

template <int w, int n, int r> u64 v10000(const char* name, const u64* c)
{
  RefPhilox<w, n, r> e(c); u64 v = 0, v100 = 0;
  for (int k = 0; k < 10000; ++k) { v = e(); if (k == 99) v100 = v; }
  printf("%-28s 10000th %llu  100th %llu\n", name, v, v100);
  return v;
}

int main()
{
  const u64 c4x32[] = {0xCD9E8D57, 0x9E3779B9, 0xD2511F53, 0xBB67AE85};
  const u64 c4x64[] = {0xCA5A826395121157ull, 0x9E3779B97F4A7C15ull, 0xD2E7470EE14C6C93ull, 0xBB67AE8584CAA73Bull};
  const u64 c4x16[] = {0xCD9E, 0x9E37, 0xD251, 0xBB67};
  const u64 c2x48[] = {0xD2B74407B1CEull, 0x9E3779B97F4Aull};
  const u64 c4x5[] = {0x1B, 0x13, 0x17, 0x0D};
  const u64 c4x17[] = {0x1CD9E, 0x09E37, 0x1D251, 0x0BB67};
  const u64 c2x63[] = {0x52B74407B1CE6E93ull, 0x1E3779B97F4A7C15ull};
  const u64 c2x8[] = {0xD2, 0x9E};
  printf("standard says 1955073260 and 3409172418970261260\n");
  v10000<32, 4, 10>("philox4x32", c4x32);
  v10000<64, 4, 10>("philox4x64", c4x64);
  v10000<16, 4, 10>("w16 n4 r10", c4x16);
  v10000<48, 2, 7>("w48 n2 r7", c2x48);
  v10000<5, 4, 6>("w5 n4 r6", c4x5);
  v10000<17, 4, 10>("w17 n4 r10", c4x17);
  v10000<63, 2, 10>("w63 n2 r10", c2x63);
  v10000<8, 2, 10>("w8 n2 r10", c2x8);
}
