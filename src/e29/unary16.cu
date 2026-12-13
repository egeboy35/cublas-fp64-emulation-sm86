// Every __half and __nv_bfloat16 input through cuda::std unary functions on the host and the device, against the
// double-precision result rounded once to the 16-bit type. Exact functions (sqrt, ceil, floor, trunc, rint, round,
// nearbyint) must match bit for bit; the others are reported by their largest ulp error and by special values.
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

#define FUNCS(X)                                                                                                     \
  X(exp, 0) X(exp2, 0) X(expm1, 0) X(log, 0) X(log2, 0) X(log10, 0) X(log1p, 0) X(sin, 0) X(cos, 0) X(tan, 0)       \
  X(asin, 0) X(acos, 0) X(atan, 0) X(sinh, 0) X(cosh, 0) X(tanh, 0) X(asinh, 0) X(acosh, 0) X(atanh, 0) X(cbrt, 0) \
  X(erf, 0) X(erfc, 0) X(tgamma, 0) X(lgamma, 0) X(sqrt, 1) X(ceil, 1) X(floor, 1) X(trunc, 1) X(rint, 1)          \
  X(round, 1) X(nearbyint, 1) X(fabs, 1) X(logb, 1)

enum Fn {
#define E(name, exact) F_##name,
  FUNCS(E)
#undef E
  F_COUNT
};
static const char* names[] = {
#define N(name, exact) #name,
  FUNCS(N)
#undef N
};
static const bool exact_fn[] = {
#define X_(name, exact) exact,
  FUNCS(X_)
#undef X_
};

template <class T>
__host__ __device__ T apply(int f, T x)
{
  switch (f)
  {
#define C(name, exact) case F_##name: return cuda::std::name(x);
    FUNCS(C)
#undef C
  }
  return x;
}

static double ref(int f, double x)
{
  switch (f)
  {
#define R(name, exact) case F_##name: return std::name(x);
    FUNCS(R)
#undef R
  }
  return x;
}

template <class T>
__global__ void k(int f, const uint16_t* in, uint16_t* out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 65536)
  {
    T v = apply<T>(f, cuda::std::bit_cast<T>(in[i]));
    out[i] = cuda::std::bit_cast<uint16_t>(v);
  }
}

static bool is_nan(uint16_t b, bool half) { return half ? ((b & 0x7C00) == 0x7C00 && (b & 0x3FF)) : ((b & 0x7F80) == 0x7F80 && (b & 0x7F)); }
static int ord(uint16_t b) { return (b & 0x8000) ? -int(b & 0x7FFF) : int(b); }

template <class T>
void run(const char* tag, bool half)
{
  std::vector<uint16_t> in(65536), hd(65536), dv(65536);
  for (int i = 0; i < 65536; ++i) in[i] = uint16_t(i);
  uint16_t *din, *dout;
  cudaMalloc(&din, 2 * 65536); cudaMalloc(&dout, 2 * 65536);
  cudaMemcpy(din, in.data(), 2 * 65536, cudaMemcpyHostToDevice);
  for (int f = 0; f < F_COUNT; ++f)
  {
    for (int i = 0; i < 65536; ++i) hd[i] = cuda::std::bit_cast<uint16_t>(apply<T>(f, cuda::std::bit_cast<T>(in[i])));
    k<T><<<256, 256>>>(f, din, dout);
    cudaMemcpy(dv.data(), dout, 2 * 65536, cudaMemcpyDeviceToHost);
    int maxh = 0, maxd = 0, badh = 0, badd = 0, spech = 0, specd = 0; int exh = -1, exd = -1;
    for (int i = 0; i < 65536; ++i)
    {
      double x = half ? (double) __half2float(cuda::std::bit_cast<__half>(in[i])) : (double) __bfloat162float(cuda::std::bit_cast<__nv_bfloat16>(in[i]));
      double r = ref(f, x);
      uint16_t want = half ? cuda::std::bit_cast<uint16_t>(__double2half(r)) : cuda::std::bit_cast<uint16_t>(__double2bfloat16(r));
      const uint16_t got[2] = {hd[i], dv[i]};
      for (int s = 0; s < 2; ++s)
      {
        uint16_t g = got[s];
        bool wn = is_nan(want, half), gn = is_nan(g, half);
        int err;
        bool special;
        if (wn || gn) { special = wn != gn; err = 0; }
        else
        {
          bool winf = (want & 0x7FFF) == (half ? 0x7C00 : 0x7F80), ginf = (g & 0x7FFF) == (half ? 0x7C00 : 0x7F80);
          special = (winf || ginf || (want & 0x7FFF) == 0 || (g & 0x7FFF) == 0) && want != g;
          err = std::abs(ord(g) - ord(want));
        }
        if (s == 0) { if (special) { ++spech; if (exh < 0) exh = i; } if (err > maxh) maxh = err; if (err > (exact_fn[f] ? 0 : 1)) { ++badh; if (exh < 0) exh = i; } }
        else        { if (special) { ++specd; if (exd < 0) exd = i; } if (err > maxd) maxd = err; if (err > (exact_fn[f] ? 0 : 1)) { ++badd; if (exd < 0) exd = i; } }
      }
    }
    bool flag = badh || badd || spech || specd;
    printf("%-7s %s %-9s host: max %5d ulp, %5d over %d ulp, %4d special | device: max %5d ulp, %5d over %d ulp, %4d special",
           flag ? "CHECK" : "ok", tag, names[f], maxh, badh, exact_fn[f] ? 0 : 1, spech, maxd, badd, exact_fn[f] ? 0 : 1, specd);
    if (exh >= 0) printf("  [host e.g. x=%#06x got %#06x]", exh, hd[exh]);
    if (exd >= 0) printf("  [device e.g. x=%#06x got %#06x]", exd, dv[exd]);
    printf("\n");
  }
  cudaFree(din); cudaFree(dout);
}

int main()
{
  run<__half>("half", true);
  run<__nv_bfloat16>("bf16", false);
}
