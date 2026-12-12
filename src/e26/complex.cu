// E33: cuda::std::complex<double> and <float> (rewritten in #13031) against libstdc++ std::complex (glibc), on the
// host, and device against host. Finite results are compared in ulps of |result|; special values (C Annex G) are
// compared by class: NaN, infinite, zero, finite.
#include <cuda/std/complex>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>

enum { MUL, DIV, ABS, ARG, EXP, LOG, LOG10, SQRT, SIN, COS, TAN, SINH, COSH, TANH, ASIN, ACOS, ATAN, ASINH, ACOSH, ATANH, POW, PROJ, POLAR, NF };
static const char* fn[NF] = {"*", "/", "abs", "arg", "exp", "log", "log10", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh",
                             "asin", "acos", "atan", "asinh", "acosh", "atanh", "pow", "proj", "polar"};

template <class T, class C, class Z>
__host__ __device__ Z apply(int f, Z a, Z b)
{
  switch (f)
  {
    case MUL: return a * b;
    case DIV: return a / b;
    case ABS: return Z(abs(a), 0);
    case ARG: return Z(arg(a), 0);
    case EXP: return exp(a);
    case LOG: return log(a);
    case LOG10: return log10(a);
    case SQRT: return sqrt(a);
    case SIN: return sin(a);
    case COS: return cos(a);
    case TAN: return tan(a);
    case SINH: return sinh(a);
    case COSH: return cosh(a);
    case TANH: return tanh(a);
    case ASIN: return asin(a);
    case ACOS: return acos(a);
    case ATAN: return atan(a);
    case ASINH: return asinh(a);
    case ACOSH: return acosh(a);
    case ATANH: return atanh(a);
    case POW: return pow(a, b);
    case PROJ: return proj(a);
    default:
      if constexpr (cuda::std::is_same_v<Z, std::complex<T>>) return std::polar(a.real(), a.imag());
      else return cuda::std::polar(a.real(), a.imag());
  }
}

template <class T>
__global__ void k(int f, const T* in, T* out, int n)
{
  using Z = cuda::std::complex<T>;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    const Z r = apply<T, int, Z>(f, Z(in[4 * i], in[4 * i + 1]), Z(in[4 * i + 2], in[4 * i + 3]));
    out[2 * i] = r.real(), out[2 * i + 1] = r.imag();
  }
}

static std::mt19937_64 rng(53);
template <class T>
static T val()
{
  const T sp[] = {0, -0.0, 1, -1, INFINITY, -INFINITY, NAN, std::numeric_limits<T>::max(), std::numeric_limits<T>::min(), (T) 0.5, (T) 2, (T) 1e-30};
  const int r = (int) (rng() % 8);
  if (r == 0) return sp[rng() % 12];
  const int emax = sizeof(T) == 4 ? 120 : 1000;
  const double m = 1 + (double) (rng() >> 11) / 0x1p53;
  const int e = r == 1 ? (int) (rng() % (2 * emax)) - emax : (int) (rng() % 20) - 10;
  return (T) std::ldexp((rng() & 1) ? -m : m, e);
}
template <class T>
static int cls(T x) { return std::isnan(x) ? 0 : std::isinf(x) ? 1 : x == 0 ? 2 : 3; }
template <class T>
static double ulps(T got, T ref, T scale) // error in ulps of the magnitude of the result
{
  const T u = std::nextafter(std::fabs(scale), (T) INFINITY) - std::fabs(scale);
  return u > 0 && std::isfinite(u) ? std::fabs((double) got - (double) ref) / (double) u : 0;
}

static int fails = 0;

template <class T>
void run(const char* tn, double tol)
{
  using Z = cuda::std::complex<T>;
  using S = std::complex<T>;
  const int n = 1 << 18;
  std::vector<T> in(4 * n), out(2 * n);
  for (auto& v : in) v = val<T>();
  T *din, *dout;
  cudaMalloc(&din, in.size() * sizeof(T)), cudaMalloc(&dout, out.size() * sizeof(T));
  cudaMemcpy(din, in.data(), in.size() * sizeof(T), cudaMemcpyHostToDevice);
  for (int f = 0; f < NF; ++f)
  {
    k<T><<<512, 128>>>(f, din, dout, n);
    cudaMemcpy(out.data(), dout, out.size() * sizeof(T), cudaMemcpyDeviceToHost);
    long cls_bad = 0, acc_bad = 0, dev_bad = 0;
    double worst = 0;
    int wi = -1, ci = -1;
    for (int i = 0; i < n; ++i)
    {
      const Z a(in[4 * i], in[4 * i + 1]), b(in[4 * i + 2], in[4 * i + 3]);
      const Z h = apply<T, int, Z>(f, a, b);
      const S s = apply<T, int, S>(f, S(a.real(), a.imag()), S(b.real(), b.imag()));
      const T hr[2] = {h.real(), h.imag()}, sr[2] = {s.real(), s.imag()};
      const T scale = std::max(std::fabs(sr[0]), std::fabs(sr[1]));
      const bool all_finite = std::isfinite(sr[0]) && std::isfinite(sr[1]) && std::isfinite(hr[0]) && std::isfinite(hr[1]);
      for (int c = 0; c < 2; ++c)
      {
        // NaN vs the rest and infinity vs finite only; the sign of zero and of a NaN part are not compared
        const int ch = cls(hr[c]), cs = cls(sr[c]);
        if (((ch == 0) != (cs == 0) || ((ch == 1) != (cs == 1) && cs != 0)) && cls_bad++ == 0) ci = i;
        if (all_finite && scale > 0 && std::isfinite(scale))
        {
          const double d = ulps(hr[c], sr[c], scale);
          if (d > worst) worst = d, wi = i;
          if (d > tol) ++acc_bad;
        }
        const T dv = out[2 * i + c];
        if (std::isfinite(hr[c]) && std::isfinite(dv) && scale > 0 && std::isfinite(scale) && ulps(dv, hr[c], scale) > 8) ++dev_bad;
      }
    }
    const bool bad = cls_bad || acc_bad;
    fails += bad;
    printf("%s complex<%s> %-5s class %ld, beyond %g ulp %ld (worst %.3g), device vs host beyond 8 ulp %ld", bad ? "FAIL" : "ok  ", tn,
           fn[f], cls_bad, tol, acc_bad, worst, dev_bad);
    if (ci >= 0)
    {
      const Z a(in[4 * ci], in[4 * ci + 1]), b(in[4 * ci + 2], in[4 * ci + 3]);
      const Z h = apply<T, int, Z>(f, a, b);
      const S s = apply<T, int, S>(f, S(a.real(), a.imag()), S(b.real(), b.imag()));
      printf("\n     class: a=(%a,%a) b=(%a,%a) -> cuda (%a,%a) std (%a,%a)", (double) a.real(), (double) a.imag(), (double) b.real(),
             (double) b.imag(), (double) h.real(), (double) h.imag(), (double) s.real(), (double) s.imag());
    }
    if (acc_bad && wi >= 0)
    {
      const Z a(in[4 * wi], in[4 * wi + 1]), b(in[4 * wi + 2], in[4 * wi + 3]);
      const Z h = apply<T, int, Z>(f, a, b);
      const S s = apply<T, int, S>(f, S(a.real(), a.imag()), S(b.real(), b.imag()));
      printf("\n     worst: a=(%a,%a) b=(%a,%a) -> cuda (%a,%a) std (%a,%a)", (double) a.real(), (double) a.imag(), (double) b.real(),
             (double) b.imag(), (double) h.real(), (double) h.imag(), (double) s.real(), (double) s.imag());
    }
    printf("\n");
  }
  cudaFree(din), cudaFree(dout);
}

int main()
{
  printf("# CCCL %d, host cuda::std::complex vs libstdc++ std::complex\n", CCCL_VERSION);
  run<double>("double", 16);
  run<float>("float", 16);
  printf("# failing (type, function): %d\n", fails);
}
