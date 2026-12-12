// Accuracy sweep of cuda::std::complex<double> and complex<float> functions, host and device, against binary128
// (libquadmath, cx_ref.cpp). Error = max component difference in ulps of max(|re|, |im|) of the reference.
#include <cuda/std/complex>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <limits>

extern "C" void cx_ref(int, double, double, double, double, double*, double*);

enum { EXP, LOG, LOG10, SQRT, SIN, COS, TAN, SINH, COSH, TANH, ASIN, ACOS, ATAN, ASINH, ACOSH, ATANH, POW, ABS, ARG, NF };
const char* names[NF] = {"exp", "log", "log10", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh",
                         "asin", "acos", "atan", "asinh", "acosh", "atanh", "pow", "abs", "arg"};

template <class T>
__host__ __device__ cuda::std::complex<T> eval(int f, cuda::std::complex<T> z, cuda::std::complex<T> w)
{
  using C = cuda::std::complex<T>;
  switch (f)
  {
    case EXP: return cuda::std::exp(z);
    case LOG: return cuda::std::log(z);
    case LOG10: return cuda::std::log10(z);
    case SQRT: return cuda::std::sqrt(z);
    case SIN: return cuda::std::sin(z);
    case COS: return cuda::std::cos(z);
    case TAN: return cuda::std::tan(z);
    case SINH: return cuda::std::sinh(z);
    case COSH: return cuda::std::cosh(z);
    case TANH: return cuda::std::tanh(z);
    case ASIN: return cuda::std::asin(z);
    case ACOS: return cuda::std::acos(z);
    case ATAN: return cuda::std::atan(z);
    case ASINH: return cuda::std::asinh(z);
    case ACOSH: return cuda::std::acosh(z);
    case ATANH: return cuda::std::atanh(z);
    case POW: return cuda::std::pow(z, w);
    case ABS: return C(cuda::std::abs(z), T(0));
    default: return C(cuda::std::arg(z), T(0));
  }
}

template <class T> __global__ void kern(int f, const T* in, T* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  auto r = eval<T>(f, {in[4 * i], in[4 * i + 1]}, {in[4 * i + 2], in[4 * i + 3]});
  out[2 * i] = r.real();
  out[2 * i + 1] = r.imag();
}

// special: 1 = reference not finite and the result differs, 2 = result not finite where the reference is finite
template <class T> double ulp_err(T gr, T gi, double rr, double ri, int& special)
{
  const T tr = (T) rr, ti = (T) ri;
  special = 0;
  auto same = [](T a, T b) { return (std::isnan(a) && std::isnan(b)) || a == b; };
  if (!std::isfinite(tr) || !std::isfinite(ti))
  {
    if (!(same(gr, tr) && same(gi, ti))) special = 1;
    return 0;
  }
  if (!std::isfinite(gr) || !std::isfinite(gi)) { special = 2; return 0; }
  const double m = std::fmax(std::fabs(rr), std::fabs(ri));
  double u;
  if (m < (double) std::numeric_limits<T>::min()) u = (double) std::numeric_limits<T>::denorm_min();
  else { int e; std::frexp(m, &e); u = std::ldexp(1.0, e - std::numeric_limits<T>::digits); }
  return std::fmax(std::fabs((double) gr - rr), std::fabs((double) gi - ri)) / u;
}

template <class T> void sweep(int f, int n_rand)
{
  const bool dbl = sizeof(T) == 8;
  std::mt19937_64 rng(1234 + f * 7 + dbl);
  std::uniform_real_distribution<double> uni(0, 1);
  std::vector<T> in;
  auto push = [&](double a, double b, double c, double d) { in.push_back((T) a); in.push_back((T) b); in.push_back((T) c); in.push_back((T) d); };
  const double inf = INFINITY, nan = NAN, big = dbl ? 1e300 : 1e37, tiny = dbl ? 1e-310 : 1e-40;
  const double sp[] = {0.0, -0.0, tiny, -tiny, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, big, -big, inf, -inf, nan};
  for (double a : sp) for (double b : sp) push(a, b, 0.5, 0.25);
  const int nspecial = (int) (in.size() / 4);
  const double wlo = -20, whi = dbl ? 9.5 : 6.5, ulo = dbl ? -60 : -28;
  for (int i = 0; i < n_rand; ++i)
  {
    const bool unit = i & 1;
    auto mag = [&]() { double u = unit ? ulo + uni(rng) * (1 - ulo) : wlo + uni(rng) * (whi - wlo); return std::exp2(u) * (uni(rng) < 0.5 ? -1 : 1); };
    double a = mag(), b = mag();
    push(a, b, -3 + 6 * uni(rng), -3 + 6 * uni(rng));
  }
  const int n = (int) (in.size() / 4);
  std::vector<T> host(2 * n), dev(2 * n);
  for (int i = 0; i < n; ++i)
  {
    auto r = eval<T>(f, {in[4 * i], in[4 * i + 1]}, {in[4 * i + 2], in[4 * i + 3]});
    host[2 * i] = r.real(); host[2 * i + 1] = r.imag();
  }
  T *din, *dout;
  cudaMalloc(&din, in.size() * sizeof(T)); cudaMalloc(&dout, dev.size() * sizeof(T));
  cudaMemcpy(din, in.data(), in.size() * sizeof(T), cudaMemcpyHostToDevice);
  kern<T><<<(n + 255) / 256, 256>>>(f, din, dout, n);
  cudaMemcpy(dev.data(), dout, dev.size() * sizeof(T), cudaMemcpyDeviceToHost);
  cudaFree(din); cudaFree(dout);

  double worst[2] = {0, 0}; int wi[2] = {-1, -1};
  long over16[2] = {0, 0}, spec[2] = {0, 0}; int sp_first[2] = {-1, -1};
  for (int i = 0; i < n; ++i)
  {
    double rr, ri;
    cx_ref(f, in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3], &rr, &ri);
    for (int s = 0; s < 2; ++s)
    {
      const std::vector<T>& g = s ? dev : host;
      int special;
      double e = ulp_err<T>(g[2 * i], g[2 * i + 1], rr, ri, special);
      if (special) { if (sp_first[s] < 0) sp_first[s] = i; ++spec[s]; continue; }
      if (i < nspecial) continue;
      if (e > 16) ++over16[s];
      if (e > worst[s]) { worst[s] = e; wi[s] = i; }
    }
  }
  for (int s = 0; s < 2; ++s)
  {
    const std::vector<T>& g = s ? dev : host;
    printf("%-6s %-6s %-6s max=%10.3g ulp  >16ulp=%6ld  special=%4ld", names[f], dbl ? "double" : "float",
           s ? "device" : "host", worst[s], over16[s], spec[s]);
    if (wi[s] >= 0)
    {
      int i = wi[s]; double rr, ri;
      cx_ref(f, in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3], &rr, &ri);
      printf("  worst z=(%.17g, %.17g)", (double) in[4 * i], (double) in[4 * i + 1]);
      if (f == POW) printf(" w=(%.17g, %.17g)", (double) in[4 * i + 2], (double) in[4 * i + 3]);
      printf(" got=(%.17g, %.17g) ref=(%.17g, %.17g)", (double) g[2 * i], (double) g[2 * i + 1], rr, ri);
    }
    if (sp_first[s] >= 0)
    {
      int i = sp_first[s]; double rr, ri;
      cx_ref(f, in[4 * i], in[4 * i + 1], in[4 * i + 2], in[4 * i + 3], &rr, &ri);
      printf("  first-special z=(%g, %g) got=(%g, %g) ref=(%g, %g)", (double) in[4 * i], (double) in[4 * i + 1],
             (double) g[2 * i], (double) g[2 * i + 1], rr, ri);
    }
    printf("\n");
  }
  fflush(stdout);
}

int main(int argc, char** argv)
{
  const int n = argc > 1 ? atoi(argv[1]) : 65536;
  for (int f = 0; f < NF; ++f)
  {
    sweep<double>(f, n);
    sweep<float>(f, n);
  }
}
