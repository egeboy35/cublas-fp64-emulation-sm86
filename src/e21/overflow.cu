// E21: cuda::{add,sub,mul,div}_overflow with mixed operand and result types, overflow_cast,
// saturating_overflow_cast and saturating_{add,sub,mul,div}_overflow (libcu++, CCCL 3.4/3.5).
// Reference: exact arithmetic in sign + 128-bit magnitude. The overflow flag must be set exactly when the exact
// result is outside the result type; when it is not set the value must equal the exact result. When it is set we
// also compare the value with the exact result wrapped modulo 2^N (the documented "truncated to the result type").
#include <cuda/numeric>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                                    \
  do                                                                                             \
  {                                                                                              \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } \
  } while (0)

using u128 = unsigned __int128;
using i128 = __int128;
using ull  = unsigned long long;
using ll   = long long;
template <class T> using lim = cuda::std::numeric_limits<T>;

struct Exact { bool neg; u128 mag; };
__host__ __device__ inline Exact mk(i128 v) { return v < 0 ? Exact{true, (u128) (-v)} : Exact{false, (u128) v}; }
template <class T> __host__ __device__ inline Exact of(T v) { return mk((i128) v); }
__host__ __device__ inline i128 as_i128(Exact e) { return e.neg ? -(i128) e.mag : (i128) e.mag; } // only when it fits
template <class R> __host__ __device__ inline bool in_range(Exact e)
{
  if (e.mag == 0) return true;
  if (e.neg) return lim<R>::is_signed && e.mag <= (u128) ((i128) 0 - (i128) lim<R>::min());
  return e.mag <= (u128) lim<R>::max();
}
template <class R> __host__ __device__ inline R wrap(Exact e) { return (R) (e.neg ? (u128) 0 - e.mag : e.mag); }
template <class R> __host__ __device__ inline R clampv(Exact e)
{
  if (in_range<R>(e)) return wrap<R>(e);
  return e.neg ? lim<R>::min() : lim<R>::max();
}

enum Op { ADD, SUB, MUL, DIV, CAST, SATCAST, SATADD, SATSUB, SATMUL, SATDIV };
__host__ __device__ inline Exact exact_of(Op op, Exact a, Exact b)
{
  switch (op)
  {
    case ADD: case SATADD: return mk(as_i128(a) + as_i128(b));
    case SUB: case SATSUB: return mk(as_i128(a) - as_i128(b));
    case MUL: case SATMUL: return Exact{a.neg != b.neg && a.mag && b.mag, a.mag * b.mag};
    case DIV: case SATDIV: { const u128 q = a.mag / b.mag; return Exact{a.neg != b.neg && q != 0, q}; }
    default: return a;
  }
}

struct Fail { ull n, nwrap; ll a, b; ll got, exp; int gotf, expf; };
__host__ __device__ inline void rec(Fail* f, bool wrap_only, ll a, ll b, ll got, ll exp, int gotf, int expf)
{
#ifdef __CUDA_ARCH__
  if (wrap_only) { atomicAdd(&f->nwrap, 1ULL); return; }
  if (atomicAdd(&f->n, 1ULL) == 0) { f->a = a; f->b = b; f->got = got; f->exp = exp; f->gotf = gotf; f->expf = expf; }
#else
  if (wrap_only) { f->nwrap++; return; }
  if (f->n++ == 0) { f->a = a; f->b = b; f->got = got; f->exp = exp; f->gotf = gotf; f->expf = expf; }
#endif
}

// R = void means "default result type" (common type) for the mixed-type functions
template <Op op, class R, class L, class Rh>
__host__ __device__ void check_pair(L l, Rh r, Fail* f)
{
  using Common = cuda::std::common_type_t<L, Rh>;
  using Act    = cuda::std::conditional_t<cuda::std::is_void_v<R>, Common, R>;
  if constexpr (op == DIV || op == SATDIV) { if (r == 0) return; }
  Act value{}; bool ovf = false;
  if constexpr (op == ADD) { auto x = cuda::add_overflow<R>(l, r); value = x.value; ovf = x.overflow; }
  if constexpr (op == SUB) { auto x = cuda::sub_overflow<R>(l, r); value = x.value; ovf = x.overflow; }
  if constexpr (op == MUL) { auto x = cuda::mul_overflow<R>(l, r); value = x.value; ovf = x.overflow; }
  if constexpr (op == DIV) { auto x = cuda::div_overflow<R>(l, r); value = x.value; ovf = x.overflow; }
  if constexpr (op == CAST) { auto x = cuda::overflow_cast<Act>(l); value = x.value; ovf = x.overflow; }
  if constexpr (op == SATCAST) { auto x = cuda::saturating_overflow_cast<Act>(l); value = x.value; ovf = x.overflow; }
  if constexpr (op == SATADD) { auto x = cuda::saturating_add_overflow(l, (L) r); value = x.value; ovf = x.overflow; }
  if constexpr (op == SATSUB) { auto x = cuda::saturating_sub_overflow(l, (L) r); value = x.value; ovf = x.overflow; }
  if constexpr (op == SATMUL) { auto x = cuda::saturating_mul_overflow(l, (L) r); value = x.value; ovf = x.overflow; }
  if constexpr (op == SATDIV) { auto x = cuda::saturating_div_overflow(l, (L) r); value = x.value; ovf = x.overflow; }
  const bool same_type_op = op == SATADD || op == SATSUB || op == SATMUL || op == SATDIV;
  const Exact a = of(l), b = same_type_op ? of((L) r) : of(r);
  const Exact e = exact_of(op, a, b);
  const bool exp_ovf = !in_range<Act>(e);
  const bool saturating = op == SATCAST || same_type_op;
  const Act exp_val = saturating ? clampv<Act>(e) : wrap<Act>(e);
  if (ovf != exp_ovf) { rec(f, false, (ll) l, (ll) r, (ll) value, (ll) exp_val, ovf, exp_ovf); return; }
  if (value != exp_val)
  {
    // a wrong value without overflow (or a wrong saturated value) is a real failure; a non-wrapped value on
    // overflow for the non-saturating functions is counted separately
    const bool wrap_only = exp_ovf && !saturating;
    rec(f, wrap_only, (ll) l, (ll) r, (ll) value, (ll) exp_val, ovf, exp_ovf);
  }
}

template <class T> const char* tn();
template <> const char* tn<void>() { return "default"; }
template <> const char* tn<signed char>() { return "int8"; }
template <> const char* tn<unsigned char>() { return "uint8"; }
template <> const char* tn<short>() { return "int16"; }
template <> const char* tn<unsigned short>() { return "uint16"; }
template <> const char* tn<int>() { return "int32"; }
template <> const char* tn<unsigned>() { return "uint32"; }
template <> const char* tn<ll>() { return "int64"; }
template <> const char* tn<ull>() { return "uint64"; }
static const char* opn[] = {"add_overflow", "sub_overflow", "mul_overflow", "div_overflow", "overflow_cast",
                            "saturating_overflow_cast", "saturating_add_overflow", "saturating_sub_overflow",
                            "saturating_mul_overflow", "saturating_div_overflow"};

template <class T>
std::vector<ll> values_of()
{
  std::vector<ll> v;
  if (sizeof(T) <= 2)
  {
    for (ll x = (ll) lim<T>::min(); x <= (ll) lim<T>::max(); ++x) v.push_back(x);
    return v;
  }
  const i128 cand[] = {0, 1, -1, 2, -2, 3, -3, 7, 127, 128, -128, -129, 255, 256, 32767, 32768, -32768, -32769, 65535, 65536,
                       2147483647LL, 2147483648LL, -2147483648LL, -2147483649LL, 4294967295LL, 4294967296LL, 46341, 65537,
                       3037000499LL, 3037000500LL, 4294967297LL, (i128) 1 << 62, ((i128) 1 << 63) - 1, (i128) 1 << 63,
                       -((i128) 1 << 63), ((i128) 1 << 64) - 1, ((i128) 1 << 64) - 2, ((i128) 1 << 63) + 1};
  for (i128 c : cand)
  {
    for (i128 d : {c, -c})
      if (d >= (i128) lim<T>::min() && d <= (i128) lim<T>::max()) v.push_back((ll) (T) d);
  }
  v.push_back((ll) lim<T>::min()); v.push_back((ll) lim<T>::max());
  v.push_back((ll) (T) (lim<T>::min() + 1)); v.push_back((ll) (T) (lim<T>::max() - 1));
  std::mt19937_64 rng(sizeof(T) * 7 + lim<T>::is_signed);
  for (int i = 0; i < 600; ++i)
  {
    ull r = rng();
    const int bits = 1 + (int) (rng() % (8 * sizeof(T)));
    if (bits < 64) r &= (1ULL << bits) - 1;
    if (lim<T>::is_signed && (rng() & 1)) r = (ull) -(ll) r;
    v.push_back((ll) (T) r);
  }
  return v;
}

template <Op op, class R, class L, class Rh>
__global__ void k_pairs(const ll* lv, int nl, const ll* rv, int nr, Fail* f)
{
  const ull total = (ull) nl * nr;
  for (ull i = (ull) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (ull) gridDim.x * blockDim.x)
    check_pair<op, R, L, Rh>((L) lv[i / nr], (Rh) rv[i % nr], f);
}

static int g_lines = 0, g_fail = 0;
static Fail* g_df;
template <Op op, class R, class L, class Rh>
void run()
{
  const std::vector<ll> lv = values_of<L>();
  const std::vector<ll> rv = (op == CAST || op == SATCAST) ? std::vector<ll>{0} : values_of<Rh>();
  ll *dl, *dr;
  CK(cudaMalloc(&dl, lv.size() * sizeof(ll))); CK(cudaMalloc(&dr, rv.size() * sizeof(ll)));
  CK(cudaMemcpy(dl, lv.data(), lv.size() * sizeof(ll), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dr, rv.data(), rv.size() * sizeof(ll), cudaMemcpyHostToDevice));
  memset(g_df, 0, sizeof(Fail));
  k_pairs<op, R, L, Rh><<<1024, 256>>>(dl, (int) lv.size(), dr, (int) rv.size(), g_df);
  CK(cudaDeviceSynchronize());
  Fail hf{};
  const size_t step = lv.size() * rv.size() > 20000000 ? 7 : 1;
  for (size_t i = 0; i < lv.size(); i += step)
    for (size_t j = 0; j < rv.size(); ++j) check_pair<op, R, L, Rh>((L) lv[i], (Rh) rv[j], &hf);
  CK(cudaFree(dl)); CK(cudaFree(dr));
  ++g_lines;
  for (int side = 0; side < 2; ++side)
  {
    const Fail& f = side ? hf : *g_df;
    if (!f.n && !f.nwrap) continue;
    ++g_fail;
    char what[160];
    if (op == CAST || op == SATCAST) snprintf(what, sizeof what, "%s<%s>(%s)", opn[op], tn<R>(), tn<L>());
    else if (op >= SATADD) snprintf(what, sizeof what, "%s(%s, %s)", opn[op], tn<L>(), tn<L>());
    else snprintf(what, sizeof what, "%s<%s>(%s, %s)", opn[op], tn<R>(), tn<L>(), tn<Rh>());
    printf("FAIL %-6s %-50s %llu wrong flag/value, %llu non-wrapped values on overflow", side ? "host" : "device", what, f.n, f.nwrap);
    if (f.n) printf("; first (%lld, %lld) -> value %lld overflow %d, expected value %lld overflow %d", f.a, f.b, f.got, f.gotf, f.exp, f.expf);
    printf("\n");
    fflush(stdout);
  }
}

template <Op op, class L, class Rh>
void run_results_full()
{
  run<op, void, L, Rh>(); run<op, signed char, L, Rh>(); run<op, unsigned char, L, Rh>(); run<op, short, L, Rh>();
  run<op, unsigned short, L, Rh>(); run<op, int, L, Rh>(); run<op, unsigned, L, Rh>(); run<op, ll, L, Rh>(); run<op, ull, L, Rh>();
}
template <Op op, class L, class Rh>
void run_results_small() { run<op, void, L, Rh>(); run<op, signed char, L, Rh>(); run<op, unsigned short, L, Rh>(); run<op, int, L, Rh>(); }
template <Op op, class L, class Rh>
void run_results_wide() { run<op, void, L, Rh>(); run<op, signed char, L, Rh>(); run<op, unsigned, L, Rh>(); run<op, ll, L, Rh>(); run<op, ull, L, Rh>(); }

template <class L, class Rh> void ops_full() { run_results_full<ADD, L, Rh>(); run_results_full<SUB, L, Rh>(); run_results_full<MUL, L, Rh>(); run_results_full<DIV, L, Rh>(); }
template <class L, class Rh> void ops_small() { run_results_small<ADD, L, Rh>(); run_results_small<SUB, L, Rh>(); run_results_small<MUL, L, Rh>(); run_results_small<DIV, L, Rh>(); }
template <class L, class Rh> void ops_wide() { run_results_wide<ADD, L, Rh>(); run_results_wide<SUB, L, Rh>(); run_results_wide<MUL, L, Rh>(); run_results_wide<DIV, L, Rh>(); }
template <class From> void casts()
{
  run<CAST, signed char, From, From>(); run<CAST, unsigned char, From, From>(); run<CAST, short, From, From>(); run<CAST, unsigned short, From, From>();
  run<CAST, int, From, From>(); run<CAST, unsigned, From, From>(); run<CAST, ll, From, From>(); run<CAST, ull, From, From>();
  run<SATCAST, signed char, From, From>(); run<SATCAST, unsigned char, From, From>(); run<SATCAST, short, From, From>(); run<SATCAST, unsigned short, From, From>();
  run<SATCAST, int, From, From>(); run<SATCAST, unsigned, From, From>(); run<SATCAST, ll, From, From>(); run<SATCAST, ull, From, From>();
}
template <class T> void sats() { run<SATADD, void, T, T>(); run<SATSUB, void, T, T>(); run<SATMUL, void, T, T>(); run<SATDIV, void, T, T>(); }

int main()
{
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s, CCCL %d\n", p.name, (int) CCCL_VERSION);
  CK(cudaMallocManaged(&g_df, sizeof(Fail)));
  printf("== mixed 8-bit operands, all 65536 pairs, all 9 result types\n");
  ops_full<signed char, signed char>(); ops_full<signed char, unsigned char>(); ops_full<unsigned char, signed char>(); ops_full<unsigned char, unsigned char>();
  printf("== 16-bit with 8-bit operands, all pairs\n");
  ops_small<short, unsigned char>(); ops_small<unsigned char, short>(); ops_small<unsigned short, signed char>(); ops_small<short, unsigned short>();
  printf("== 32/64-bit operands, edge values and random\n");
  ops_wide<int, unsigned>(); ops_wide<unsigned, int>(); ops_wide<ll, ull>(); ops_wide<ull, ll>(); ops_wide<int, ll>();
  ops_wide<unsigned, ll>(); ops_wide<ll, unsigned>(); ops_wide<short, unsigned>(); ops_wide<unsigned char, ll>(); ops_wide<signed char, ull>();
  printf("== casts\n");
  casts<signed char>(); casts<unsigned char>(); casts<short>(); casts<unsigned short>(); casts<int>(); casts<unsigned>(); casts<ll>(); casts<ull>();
  printf("== saturating same-type\n");
  sats<signed char>(); sats<unsigned char>(); sats<short>(); sats<unsigned short>(); sats<int>(); sats<unsigned>(); sats<ll>(); sats<ull>();
  printf("# %d function/type combinations checked, %d failing (device and host counted separately)\n", g_lines, g_fail);
  return 0;
}
