// E22: cuda::std::to_chars / from_chars for integers (host and device) against libstdc++ std::to_chars /
// std::from_chars: every base 2..36, edge values, random values, every too-small buffer length, and a set of
// valid / invalid / overflowing inputs for from_chars.
#include <cuda/std/charconv>
#include <cuda/std/limits>

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#define CK(x)                                                                                    \
  do                                                                                             \
  {                                                                                              \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } \
  } while (0)

using ll  = long long;
using ull = unsigned long long;
constexpr int BUF = 136;

// one to_chars job: value bits, base, buffer length; result: ec, length written, text
struct TJob { unsigned __int128 bits; int base; int len; };
struct TRes { int ec; int n; char s[BUF]; };
// one from_chars job: text, base; result: ec, consumed, value bits
struct FJob { char s[48]; int n; int base; };
struct FRes { int ec; int consumed; unsigned __int128 bits; };

static int ec_code(std::errc e) { return e == std::errc{} ? 0 : e == std::errc::value_too_large ? 1 : e == std::errc::invalid_argument ? 2 : e == std::errc::result_out_of_range ? 3 : 9; }
__host__ __device__ inline int ec_code_c(cuda::std::errc e)
{
  return e == cuda::std::errc{} ? 0 : e == cuda::std::errc::value_too_large ? 1 : e == cuda::std::errc::invalid_argument ? 2 : e == cuda::std::errc::result_out_of_range ? 3 : 9;
}

template <class T>
__host__ __device__ void do_to(const TJob& j, TRes& r)
{
  char buf[BUF];
  for (int i = 0; i < BUF; ++i) buf[i] = '#';
  const auto res = cuda::std::to_chars(buf, buf + j.len, (T) j.bits, j.base);
  r.ec = ec_code_c(res.ec);
  r.n  = (int) (res.ptr - buf);
  for (int i = 0; i < BUF; ++i) r.s[i] = buf[i];
}
template <class T>
__host__ __device__ void do_from(const FJob& j, FRes& r)
{
  T v = (T) 0x5A;
  const auto res = cuda::std::from_chars(j.s, j.s + j.n, v, j.base);
  r.ec = ec_code_c(res.ec); r.consumed = (int) (res.ptr - j.s); r.bits = (unsigned __int128) v;
}
template <class T> __global__ void k_to(const TJob* j, TRes* r, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) do_to<T>(j[i], r[i]); }
template <class T> __global__ void k_from(const FJob* j, FRes* r, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) do_from<T>(j[i], r[i]); }

static int g_fail = 0;

// own references (needed for __int128, which libstdc++ does not support in strict mode); checked against
// libstdc++ for the other types
struct RefTo { std::errc ec; char* ptr; };
template <class T>
RefTo ref_to_chars(char* first, char* last, T v, int base)
{
  using U = cuda::std::make_unsigned_t<T>;
  char digits[BUF]; int n = 0;
  const bool neg = v < 0;
  U u = neg ? (U) (U(0) - (U) v) : (U) v;
  do { const int d = (int) (u % (U) base); digits[n++] = (char) (d < 10 ? '0' + d : 'a' + d - 10); u /= (U) base; } while (u);
  const int need = n + (neg ? 1 : 0);
  if (last - first < need) return {std::errc::value_too_large, last};
  char* p = first;
  if (neg) *p++ = '-';
  while (n) *p++ = digits[--n];
  return {std::errc{}, p};
}
struct RefFrom { std::errc ec; const char* ptr; };
template <class T>
RefFrom ref_from_chars(const char* first, const char* last, T& value, int base)
{
  using U = cuda::std::make_unsigned_t<T>;
  const char* p = first;
  bool neg = false;
  if (cuda::std::is_signed_v<T> && p < last && *p == '-') { neg = true; ++p; }
  auto dig = [&](char c) { int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'z' ? c - 'a' + 10 : c >= 'A' && c <= 'Z' ? c - 'A' + 10 : 99; return d < base ? d : -1; };
  const char* q = p;
  unsigned __int128 acc = 0; bool over = false;
  const unsigned __int128 limit = neg ? (unsigned __int128) (U) (U(0) - (U) cuda::std::numeric_limits<T>::min()) : (unsigned __int128) cuda::std::numeric_limits<T>::max();
  while (q < last && dig(*q) >= 0)
  {
    if (!over)
    {
      if (acc > (limit - (unsigned) dig(*q)) / (unsigned) base) over = true;
      else acc = acc * (unsigned) base + (unsigned) dig(*q);
    }
    ++q;
  }
  if (q == p) return {std::errc::invalid_argument, first};
  if (over || acc > limit) return {std::errc::result_out_of_range, q};
  value = neg ? (T) (U(0) - (U) acc) : (T) acc;
  return {std::errc{}, q};
}
template <class T> constexpr bool std_supported = sizeof(T) <= 8;
static size_t g_ref_disagree = 0;

template <class T>
void test_type(const char* name)
{
  using L = cuda::std::numeric_limits<T>;
  std::mt19937_64 rng(sizeof(T) * 31 + L::is_signed);
  // values
  std::vector<T> vals = {T(0), T(1), L::max(), L::min(), T(L::max() - 1), T(L::min() + 1), T(L::max() / 2), T(L::min() / 2)};
  if (L::is_signed) vals.push_back(T(-1));
  for (int b = 2; b <= 36; ++b) // powers of each base and their neighbours
  {
    unsigned __int128 p = 1;
    const unsigned __int128 mx = (unsigned __int128) L::max();
    while (true)
    {
      for (unsigned __int128 d : {p - 1, p, p + 1})
      {
        if (d > mx) continue;
        vals.push_back((T) d);
        if (L::is_signed) vals.push_back((T) (T(0) - (T) d));
      }
      if (p > mx / (unsigned) b) break; // the next power would not fit
      p *= (unsigned) b;
    }
  }
  for (int i = 0; i < 300; ++i) vals.push_back((T) rng());
  // to_chars jobs: every base, full buffer and every shorter length
  std::vector<TJob> tj;
  for (T v : vals)
  {
    for (int b = 2; b <= 36; ++b)
    {
      char tmp[BUF];
      const auto ref = ref_to_chars(tmp, tmp + BUF, v, b);
      const int need = (int) (ref.ptr - tmp);
      const bool wide = sizeof(T) > 8; // keep the 128-bit job count (and memory) bounded
      for (int len = 0; len <= need + 1; ++len)
        if (len == need || len == need + 1 || len == 0 || len == need - 1 || (!wide && len < need && (rng() % 4) == 0))
          tj.push_back({(unsigned __int128) v, b, len});
    }
  }
  TJob* dj; TRes* dr;
  CK(cudaMallocManaged(&dj, tj.size() * sizeof(TJob))); CK(cudaMallocManaged(&dr, tj.size() * sizeof(TRes)));
  memcpy(dj, tj.data(), tj.size() * sizeof(TJob));
  k_to<T><<<(unsigned) ((tj.size() + 127) / 128), 128>>>(dj, dr, (int) tj.size());
  CK(cudaDeviceSynchronize());
  size_t bad_h = 0, bad_d = 0; std::string first;
  for (size_t i = 0; i < tj.size(); ++i)
  {
    char ref[BUF]; for (int k = 0; k < BUF; ++k) ref[k] = '#';
    const auto rr = ref_to_chars(ref, ref + tj[i].len, (T) tj[i].bits, tj[i].base);
    const int rec = ec_code(rr.ec), rn = (int) (rr.ptr - ref);
    if constexpr (std_supported<T>)
    {
      char sref[BUF]; for (int k = 0; k < BUF; ++k) sref[k] = '#';
      const auto sr = std::to_chars(sref, sref + tj[i].len, (T) tj[i].bits, tj[i].base);
      if (ec_code(sr.ec) != rec || (int) (sr.ptr - sref) != rn || (rec == 0 && memcmp(sref, ref, rn))) ++g_ref_disagree;
    }
    TRes h; do_to<T>(tj[i], h);
    // on success compare the written characters; on value_too_large the standard requires ptr == last
    auto same = [&](const TRes& g) {
      if (g.ec != rec || g.n != rn) return false;
      if (rec == 0 && memcmp(g.s, ref, rn) != 0) return false;
      return true;
    };
    for (int side = 0; side < 2; ++side)
    {
      const TRes& g = side ? dr[i] : h;
      if (!same(g))
      {
        (side ? bad_d : bad_h)++;
        if (first.empty())
        {
          char msg[400];
          snprintf(msg, sizeof msg, "%s to_chars(value=%lld, base=%d, buffer=%d): got ec=%d len=%d \"%.*s\", expected ec=%d len=%d \"%.*s\"",
                   side ? "device" : "host", (ll) (T) tj[i].bits, tj[i].base, tj[i].len, g.ec, g.n, g.ec == 0 ? g.n : 0, g.s, rec, rn,
                   rec == 0 ? rn : 0, ref);
          first = msg;
        }
      }
    }
  }
  CK(cudaFree(dj)); CK(cudaFree(dr));
  printf("%s to_chars<%s>: %zu cases, host %zu wrong, device %zu wrong%s%s\n", (bad_h || bad_d) ? "FAIL" : "ok  ", name, tj.size(),
         bad_h, bad_d, first.empty() ? "" : "; first: ", first.c_str());
  if (bad_h || bad_d) ++g_fail;

  // from_chars jobs
  std::vector<FJob> fj;
  auto add = [&](const std::string& s, int base) { FJob j{}; strncpy(j.s, s.c_str(), sizeof j.s - 1); j.n = (int) std::min<size_t>(s.size(), sizeof j.s - 1); j.base = base; fj.push_back(j); };
  const char* fixed[] = {"", "-", "+", "+1", "-0", "0", "00", "007", "0x1f", "1a", "A", "z", "Z", "-z", " 1", "1 ", "--1", "-+1", "9", "10", "11",
                         "ff", "FF", "fF", "7f", "80", "-80", "-81", "100", "-100", "ffffffffffffffffffffffffffffffffff", "zz", "ZZ", "1_000"};
  for (int b = 2; b <= 36; ++b)
  {
    for (const char* s : fixed) add(s, b);
    for (T v : vals)
    {
      char tmp[BUF];
      auto r = ref_to_chars(tmp, tmp + BUF, v, b);
      std::string s(tmp, r.ptr);
      if (s.size() >= 40) continue;
      add(s, b);
      add(s + "!", b);                                     // trailing junk
      std::string up = s; for (auto& c : up) c = (char) toupper(c);
      add(up, b);                                          // upper-case digits
      add(s + (b <= 10 ? "9" : "z"), b);                   // one more digit: often out of range
      if (s[0] != '-' && !L::is_signed) add("-" + s, b);   // minus sign on unsigned
    }
  }
  FJob* dfj; FRes* dfr;
  CK(cudaMallocManaged(&dfj, fj.size() * sizeof(FJob))); CK(cudaMallocManaged(&dfr, fj.size() * sizeof(FRes)));
  memcpy(dfj, fj.data(), fj.size() * sizeof(FJob));
  k_from<T><<<(unsigned) ((fj.size() + 127) / 128), 128>>>(dfj, dfr, (int) fj.size());
  CK(cudaDeviceSynchronize());
  bad_h = bad_d = 0; first.clear();
  for (size_t i = 0; i < fj.size(); ++i)
  {
    T v = (T) 0x5A;
    const auto rr = ref_from_chars(fj[i].s, fj[i].s + fj[i].n, v, fj[i].base);
    const int rec = ec_code(rr.ec), rcon = (int) (rr.ptr - fj[i].s);
    if constexpr (std_supported<T>)
    {
      T sv = (T) 0x5A;
      const auto sr = std::from_chars(fj[i].s, fj[i].s + fj[i].n, sv, fj[i].base);
      if (ec_code(sr.ec) != rec || (int) (sr.ptr - fj[i].s) != rcon || sv != v) ++g_ref_disagree;
    }
    FRes h; do_from<T>(fj[i], h);
    for (int side = 0; side < 2; ++side)
    {
      const FRes& g = side ? dfr[i] : h;
      const bool ok = g.ec == rec && g.consumed == rcon && g.bits == (unsigned __int128) v;
      if (!ok)
      {
        (side ? bad_d : bad_h)++;
        if (first.empty())
        {
          char msg[300];
          snprintf(msg, sizeof msg, "%s from_chars(\"%.*s\", base %d): got ec=%d consumed=%d value=%lld, expected ec=%d consumed=%d value=%lld",
                   side ? "device" : "host", fj[i].n, fj[i].s, fj[i].base, g.ec, g.consumed, (ll) (T) g.bits, rec, rcon, (ll) v);
          first = msg;
        }
      }
    }
  }
  CK(cudaFree(dfj)); CK(cudaFree(dfr));
  printf("%s from_chars<%s>: %zu cases, host %zu wrong, device %zu wrong%s%s\n", (bad_h || bad_d) ? "FAIL" : "ok  ", name, fj.size(),
         bad_h, bad_d, first.empty() ? "" : "; first: ", first.c_str());
  if (bad_h || bad_d) ++g_fail;
  fflush(stdout);
}

int main()
{
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s, CCCL %d, reference libstdc++ %d\n", p.name, (int) CCCL_VERSION, (int) __GLIBCXX__);
  test_type<signed char>("int8"); test_type<unsigned char>("uint8"); test_type<short>("int16"); test_type<unsigned short>("uint16");
  test_type<int>("int32"); test_type<unsigned>("uint32"); test_type<long>("long"); test_type<unsigned long>("ulong");
  test_type<ll>("int64"); test_type<ull>("uint64"); test_type<__int128>("int128"); test_type<unsigned __int128>("uint128");
  printf("# failing groups: %d (own reference disagreed with libstdc++ in %zu cases)\n", g_fail, g_ref_disagree);
  return 0;
}
