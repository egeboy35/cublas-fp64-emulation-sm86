// cuda::std::complex<float>/<double> multiplication and division (host and device) against binary128.
// Normwise error in eps; spurious overflow / underflow / NaN counted apart.
#include <cuda/std/complex>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <quadmath.h>

template <class T>
__global__ void kern(int op, const cuda::std::complex<T>* a, const cuda::std::complex<T>* b, cuda::std::complex<T>* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = op ? a[i] / b[i] : a[i] * b[i];
}

template <class T>
struct Stat { double max_err = 0; long big = 0, nonfinite = 0, zero = 0; int worst = -1; };

template <class T>
void account(Stat<T>& s, int i, cuda::std::complex<T> got, __float128 rr, __float128 ri)
{
  const T fr = (T) rr, fi = (T) ri;
  const bool ref_fin = std::isfinite(fr) && std::isfinite(fi);
  const bool got_fin = std::isfinite(got.real()) && std::isfinite(got.imag());
  if (ref_fin != got_fin) { ++s.nonfinite; if (s.worst < 0) s.worst = i; return; }
  if (!ref_fin) return;
  const __float128 mag = sqrtq(rr * rr + ri * ri);
  if (mag < (__float128) std::numeric_limits<T>::min()) return;
  if (got.real() == 0 && got.imag() == 0) { ++s.zero; s.worst = i; return; }
  const __float128 dr = (__float128) got.real() - rr, di = (__float128) got.imag() - ri;
  const double err = (double) (sqrtq(dr * dr + di * di) / mag / (__float128) std::numeric_limits<T>::epsilon());
  if (err > 16) ++s.big;
  if (err > s.max_err) { s.max_err = err; if (s.nonfinite == 0 && s.zero == 0) s.worst = i; }
}

template <class T>
void sweep(const char* tname, int emin, int emax, int n, unsigned seed)
{
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int> ed(emin, emax);
  std::uniform_real_distribution<double> md(1.0, 2.0);
  auto gen = [&] { return (T) (std::ldexp(md(rng), ed(rng)) * ((rng() & 1) ? 1 : -1)); };
  std::vector<cuda::std::complex<T>> a(n), b(n), out(n);
  for (int i = 0; i < n; ++i) { a[i] = {gen(), gen()}; b[i] = {gen(), gen()}; }
  cuda::std::complex<T> *da, *db, *dout;
  cudaMalloc(&da, n * sizeof(a[0])); cudaMalloc(&db, n * sizeof(a[0])); cudaMalloc(&dout, n * sizeof(a[0]));
  cudaMemcpy(da, a.data(), n * sizeof(a[0]), cudaMemcpyHostToDevice);
  cudaMemcpy(db, b.data(), n * sizeof(a[0]), cudaMemcpyHostToDevice);
  for (int op = 0; op < 2; ++op)
  {
    kern<T><<<(n + 255) / 256, 256>>>(op, da, db, dout, n);
    cudaMemcpy(out.data(), dout, n * sizeof(a[0]), cudaMemcpyDeviceToHost);
    Stat<T> h, d;
    for (int i = 0; i < n; ++i)
    {
      const __float128 ar = a[i].real(), ai = a[i].imag(), br = b[i].real(), bi = b[i].imag();
      __float128 rr, ri;
      if (op == 0) { rr = ar * br - ai * bi; ri = ar * bi + ai * br; }
      else { const __float128 den = br * br + bi * bi; rr = (ar * br + ai * bi) / den; ri = (ai * br - ar * bi) / den; }
      account(h, i, op ? a[i] / b[i] : a[i] * b[i], rr, ri);
      account(d, i, out[i], rr, ri);
    }
    printf("%s %s exps [%d,%d]: host max %8.1f eps, >16 eps %5ld, spurious nonfinite %5ld, zero %5ld | device max %8.1f eps, >16 eps %5ld, nonfinite %5ld, zero %5ld\n",
           tname, op ? "div" : "mul", emin, emax, h.max_err, h.big, h.nonfinite, h.zero, d.max_err, d.big, d.nonfinite, d.zero);
    for (const Stat<T>* s : {&h, &d})
      if (s->worst >= 0 && (s->max_err > 16 || s->nonfinite || s->zero))
      {
        const int i = s->worst;
        const auto g = (s == &h) ? (op ? a[i] / b[i] : a[i] * b[i]) : out[i];
        printf("    %s example: (%.9g, %.9g) %c (%.9g, %.9g) = (%.9g, %.9g)\n", s == &h ? "host" : "device",
               (double) a[i].real(), (double) a[i].imag(), op ? '/' : '*', (double) b[i].real(), (double) b[i].imag(),
               (double) g.real(), (double) g.imag());
      }
  }
  cudaFree(da); cudaFree(db); cudaFree(dout);
}

int main()
{
  sweep<float>("float ", -30, 30, 1 << 20, 1);
  sweep<float>("float ", -149, 127, 1 << 20, 2);
  sweep<double>("double", -60, 60, 1 << 20, 3);
  sweep<double>("double", -1074, 1023, 1 << 20, 4);
  return 0;
}
