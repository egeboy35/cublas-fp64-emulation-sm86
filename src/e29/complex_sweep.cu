// Accuracy sweep of cuda::std::complex<float> / <double> functions on host and device against libquadmath __complex128.
// Error is normwise: |got - exact| / |exact| in units of the type's epsilon. Non-finite disagreements are counted apart.
#include <cuda/std/complex>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
extern "C" {
#include <quadmath.h>
}

#define FUNCS(X) X(exp) X(log) X(log10) X(sqrt) X(sin) X(cos) X(tan) X(asin) X(acos) X(atan) \
                 X(sinh) X(cosh) X(tanh) X(asinh) X(acosh) X(atanh) X(abs) X(arg)

enum { 
#define E(f) F_##f,
FUNCS(E)
#undef E
NF };
static const char* names[] = {
#define S(f) #f,
FUNCS(S)
#undef S
};

template <class T>
__host__ __device__ cuda::std::complex<T> apply(int f, cuda::std::complex<T> z)
{
  using namespace cuda::std;
  switch (f)
  {
#define C(fn) case F_##fn: return complex<T>(fn(z));
    FUNCS(C)
#undef C
  }
  return {};
}

__complex128 qapply(int f, __complex128 z)
{
  switch (f)
  {
    case F_exp: return cexpq(z);
    case F_log: return clogq(z);
    case F_log10: return clog10q(z);
    case F_sqrt: return csqrtq(z);
    case F_sin: return csinq(z);
    case F_cos: return ccosq(z);
    case F_tan: return ctanq(z);
    case F_asin: return casinq(z);
    case F_acos: return cacosq(z);
    case F_atan: return catanq(z);
    case F_sinh: return csinhq(z);
    case F_cosh: return ccoshq(z);
    case F_tanh: return ctanhq(z);
    case F_asinh: return casinhq(z);
    case F_acosh: return cacoshq(z);
    case F_atanh: return catanhq(z);
    case F_abs: { __complex128 r; __real__ r = cabsq(z); __imag__ r = 0; return r; }
    case F_arg: { __complex128 r; __real__ r = cargq(z); __imag__ r = 0; return r; }
  }
  return 0;
}

template <class T>
__global__ void kern(int f, const cuda::std::complex<T>* in, cuda::std::complex<T>* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = apply<T>(f, in[i]);
}

template <class T>
struct Stat { double max_err = 0; long big = 0, nonfinite = 0; cuda::std::complex<T> worst_z{}, worst_got{}; __complex128 worst_ref = 0; };

template <class T>
void account(Stat<T>& s, cuda::std::complex<T> z, cuda::std::complex<T> got, __complex128 ref)
{
  const __float128 rr = crealq(ref), ri = cimagq(ref);
  const T fr = (T) rr, fi = (T) ri;
  const bool ref_fin = std::isfinite(fr) && std::isfinite(fi);
  const bool got_fin = std::isfinite(got.real()) && std::isfinite(got.imag());
  if (ref_fin != got_fin) { ++s.nonfinite; return; }
  if (!ref_fin) return;
  const __float128 mag = sqrtq(rr * rr + ri * ri);
  if (mag < (__float128) std::numeric_limits<T>::min()) return; // tiny results: skip (absolute errors)
  const __float128 dr = (__float128) got.real() - rr, di = (__float128) got.imag() - ri;
  const double err = (double) (sqrtq(dr * dr + di * di) / mag / (__float128) std::numeric_limits<T>::epsilon());
  if (err > 64) ++s.big;
  if (err > s.max_err) { s.max_err = err; s.worst_z = z; s.worst_got = got; s.worst_ref = ref; }
}

template <class T>
void sweep(const char* tname, int emin, int emax, int n, unsigned seed)
{
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int> ed(emin, emax);
  std::uniform_real_distribution<double> md(1.0, 2.0);
  std::vector<cuda::std::complex<T>> in(n), out(n);
  for (auto& z : in)
  {
    T re = (T) std::ldexp(md(rng), ed(rng)) * ((rng() & 1) ? 1 : -1);
    T im = (T) std::ldexp(md(rng), ed(rng)) * ((rng() & 1) ? 1 : -1);
    if ((rng() & 15) == 0) re = 0;
    if ((rng() & 15) == 0) im = 0;
    z = {re, im};
  }
  cuda::std::complex<T> *din, *dout;
  cudaMalloc(&din, n * sizeof(in[0]));
  cudaMalloc(&dout, n * sizeof(in[0]));
  cudaMemcpy(din, in.data(), n * sizeof(in[0]), cudaMemcpyHostToDevice);
  printf("== %s, exponents [%d, %d], %d inputs\n", tname, emin, emax, n);
  for (int f = 0; f < NF; ++f)
  {
    kern<T><<<(n + 255) / 256, 256>>>(f, din, dout, n);
    cudaMemcpy(out.data(), dout, n * sizeof(in[0]), cudaMemcpyDeviceToHost);
    Stat<T> h, d;
    for (int i = 0; i < n; ++i)
    {
      __complex128 q;
      __real__ q = (__float128) in[i].real();
      __imag__ q = (__float128) in[i].imag();
      const __complex128 ref = qapply(f, q);
      account(h, in[i], apply<T>(f, in[i]), ref);
      account(d, in[i], out[i], ref);
    }
    printf("%-6s host max %10.1f eps, >64 eps %6ld, nonfinite %5ld | device max %10.1f eps, >64 eps %6ld, nonfinite %5ld\n",
           names[f], h.max_err, h.big, h.nonfinite, d.max_err, d.big, d.nonfinite);
    const Stat<T>& w = h.max_err >= d.max_err ? h : d;
    if (w.max_err > 64)
      printf("       worst (%s): z=(%.9g, %.9g) got=(%.9g, %.9g) exact=(%.9g, %.9g)\n", &w == &h ? "host" : "device",
             (double) w.worst_z.real(), (double) w.worst_z.imag(), (double) w.worst_got.real(), (double) w.worst_got.imag(),
             (double) crealq(w.worst_ref), (double) cimagq(w.worst_ref));
  }
  cudaFree(din);
  cudaFree(dout);
}

int main()
{
  sweep<float>("float", -20, 20, 1 << 18, 1);
  sweep<float>("float", -140, 120, 1 << 18, 2);
  sweep<double>("double", -40, 40, 1 << 17, 3);
  sweep<double>("double", -1000, 1000, 1 << 17, 4);
  return 0;
}
