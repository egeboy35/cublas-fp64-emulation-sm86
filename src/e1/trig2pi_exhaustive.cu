// E8: exhaustive check of __sin2pif / __cos2pif / __sincos2pif over all 2^32 float inputs against the
// documented special cases in crt/device_functions.h (CUDA 13.5) and a double-precision reference.
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)

enum {
  SINCOS_SIN_MISMATCH, SINCOS_COS_MISMATCH,
  ZERO_SIN_WRONG, ZERO_COS_WRONG, INF_NOT_NAN, NAN_NOT_NAN,
  DENORM_IN_SIN_NOT_ZERO, DENORM_IN_COS_NOT_ONE, DENORM_OUT_SIN, DENORM_OUT_COS,
  OUT_OF_RANGE, NOT_ODD, NOT_EVEN, NCOUNT
};
static const char* cname[NCOUNT] = {
  "__sincos2pif sine != __sin2pif (bits)", "__sincos2pif cosine != __cos2pif (bits)",
  "__sin2pif(+-0) != +-0", "__cos2pif(+-0) != +1", "+-Inf input, result not NaN", "NaN input, result not NaN",
  "denormal input, __sin2pif not sign-preserving 0", "denormal input, __cos2pif not 1",
  "__sin2pif returned a denormal", "__cos2pif returned a denormal",
  "|result| > 1 for finite input", "__sin2pif(-x) != -__sin2pif(x)", "__cos2pif(-x) != __cos2pif(x)"};

__device__ unsigned long long d_count[NCOUNT];
__device__ unsigned long long d_first[NCOUNT];   // first offending input bits + 1
__device__ unsigned int d_maxerr_sin[256];        // per biased exponent of x: max abs error (float bits)
__device__ unsigned int d_maxerr_cos[256];
__device__ unsigned long long d_worst_sin;        // (err bits << 32) | x bits

__device__ void hit(int i, uint32_t xb)
{
  atomicAdd(&d_count[i], 1ULL);
  atomicCAS(&d_first[i], 0ULL, (unsigned long long)xb + 1);
}
__device__ bool is_denorm(float f) { return f != 0.0f && fabsf(f) < FLT_MIN; }

__global__ void check(uint64_t start, uint64_t count)
{
  for (uint64_t t = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; t < count; t += (uint64_t)gridDim.x * blockDim.x) {
    uint32_t xb = (uint32_t)(start + t);
    float x = __uint_as_float(xb);
    float s = __sin2pif(x), c = __cos2pif(x), ss, cc;
    __sincos2pif(x, &ss, &cc);
    if (__float_as_uint(ss) != __float_as_uint(s) && !(isnan(ss) && isnan(s))) hit(SINCOS_SIN_MISMATCH, xb);
    if (__float_as_uint(cc) != __float_as_uint(c) && !(isnan(cc) && isnan(c))) hit(SINCOS_COS_MISMATCH, xb);
    if (isnan(x)) { if (!isnan(s) || !isnan(c)) hit(NAN_NOT_NAN, xb); continue; }
    if (isinf(x)) { if (!isnan(s) || !isnan(c)) hit(INF_NOT_NAN, xb); continue; }
    if (x == 0.0f) {
      if (__float_as_uint(s) != xb) hit(ZERO_SIN_WRONG, xb);
      if (c != 1.0f) hit(ZERO_COS_WRONG, xb);
      continue;
    }
    if (is_denorm(x)) {
      if (!(s == 0.0f && signbit(s) == signbit(x))) hit(DENORM_IN_SIN_NOT_ZERO, xb);
      if (c != 1.0f) hit(DENORM_IN_COS_NOT_ONE, xb);
      continue;
    }
    if (is_denorm(s)) hit(DENORM_OUT_SIN, xb);
    if (is_denorm(c)) hit(DENORM_OUT_COS, xb);
    if (fabsf(s) > 1.0f || fabsf(c) > 1.0f) hit(OUT_OF_RANGE, xb);
    if (!signbit(x)) {
      float sn = __sin2pif(-x), cn = __cos2pif(-x);
      if (__float_as_uint(sn) != __float_as_uint(-s)) hit(NOT_ODD, xb);
      if (__float_as_uint(cn) != __float_as_uint(c)) hit(NOT_EVEN, xb);
    }
    double rs = sinpi(2.0 * (double)x), rc = cospi(2.0 * (double)x);
    float es = (float)fabs((double)s - rs), ec = (float)fabs((double)c - rc);
    int e = (xb >> 23) & 0xff;
    atomicMax(&d_maxerr_sin[e], __float_as_uint(es));
    atomicMax(&d_maxerr_cos[e], __float_as_uint(ec));
    atomicMax(&d_worst_sin, ((unsigned long long)__float_as_uint(es) << 32) | xb);
  }
}

int main()
{
  const uint64_t total = 1ULL << 32, chunk = 1ULL << 26;
  for (uint64_t s = 0; s < total; s += chunk) { check<<<1024, 256>>>(s, chunk); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
  unsigned long long cnt[NCOUNT], first[NCOUNT], worst; unsigned int ms[256], mc[256];
  CK(cudaMemcpyFromSymbol(cnt, d_count, sizeof cnt)); CK(cudaMemcpyFromSymbol(first, d_first, sizeof first));
  CK(cudaMemcpyFromSymbol(ms, d_maxerr_sin, sizeof ms)); CK(cudaMemcpyFromSymbol(mc, d_maxerr_cos, sizeof mc));
  CK(cudaMemcpyFromSymbol(&worst, d_worst_sin, sizeof worst));
  printf("== contract checks over all 2^32 inputs\n");
  for (int i = 0; i < NCOUNT; i++) {
    float fx; uint32_t b = (uint32_t)(first[i] - 1); memcpy(&fx, &b, 4);
    if (cnt[i]) printf("  %-48s %llu inputs, first x = %a (0x%08x)\n", cname[i], cnt[i], fx, b);
    else        printf("  %-48s 0\n", cname[i]);
  }
  printf("== max abs error vs double sinpi/cospi(2x), by |x| range\n");
  struct R { const char* name; int lo, hi; } rs[] = {
    {"[2^-126, 2^-20)", 1, 107}, {"[2^-20, 2^-10)", 107, 117}, {"[2^-10, 0.25)", 117, 125}, {"[0.25, 0.5)", 125, 126},
    {"[0.5, 1)", 126, 127}, {"[1, 2^10)", 127, 137}, {"[2^10, 2^20)", 137, 147}, {"[2^20, 2^23)", 147, 150}, {"[2^23, max]", 150, 255}};
  for (auto& r : rs) {
    unsigned int a = 0, b = 0; for (int e = r.lo; e < r.hi; e++) { a = ms[e] > a ? ms[e] : a; b = mc[e] > b ? mc[e] : b; }
    float fa, fb; memcpy(&fa, &a, 4); memcpy(&fb, &b, 4);
    printf("  %-18s sin %.3e (2^%.2f)   cos %.3e (2^%.2f)\n", r.name, fa, log2f(fa), fb, log2f(fb));
  }
  uint32_t wx = (uint32_t)(worst & 0xffffffffu), we = (uint32_t)(worst >> 32); float fwx, fwe; memcpy(&fwx, &wx, 4); memcpy(&fwe, &we, 4);
  printf("== worst __sin2pif input: x = %a (%.9g), abs error %.3e\n", fwx, fwx, fwe);
  return 0;
}
