// complex<__half> and complex<__nv_bfloat16>: *, /, abs, exp, log, sqrt against a binary128 reference. Normwise error in
// units of the type's epsilon; spurious inf / NaN / zero counted apart. Host and device.
#include <cuda/std/complex>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <quadmath.h>

__host__ __device__ inline unsigned long long mix(unsigned long long z)
{
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

template <class H>
__host__ __device__ H bits_to(unsigned short b) { return cuda::std::bit_cast<H>(b); }

enum { MUL, DIV, ABS, EXP, LOG, SQRT, NOP };
static const char* opn[] = {"mul", "div", "abs", "exp", "log", "sqrt"};

template <class H>
__host__ __device__ cuda::std::complex<H> apply(int op, cuda::std::complex<H> a, cuda::std::complex<H> b)
{
  switch (op)
  {
    case MUL: return a * b;
    case DIV: return a / b;
    case ABS: return cuda::std::complex<H>(cuda::std::abs(a), H(0.0f));
    case EXP: return cuda::std::exp(a);
    case LOG: return cuda::std::log(a);
    default: return cuda::std::sqrt(a);
  }
}

template <class H>
__global__ void kern(int op, const cuda::std::complex<H>* a, const cuda::std::complex<H>* b, cuda::std::complex<H>* o, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = apply<H>(op, a[i], b[i]);
}

__complex128 qref(int op, __complex128 a, __complex128 b)
{
  switch (op)
  {
    case MUL: return a * b;
    case DIV: { __float128 br = crealq(b), bi = cimagq(b), ar = crealq(a), ai = cimagq(a), den = br * br + bi * bi;
                __complex128 r; __real__ r = (ar * br + ai * bi) / den; __imag__ r = (ai * br - ar * bi) / den; return r; }
    case ABS: { __complex128 r; __real__ r = cabsq(a); __imag__ r = 0; return r; }
    case EXP: return cexpq(a);
    case LOG: return clogq(a);
    default: return csqrtq(a);
  }
}

template <class H>
void run(const char* name, float eps, float maxv, float minv)
{
  const int n = 1 << 20;
  std::vector<cuda::std::complex<H>> a(n), b(n), o(n);
  for (int i = 0; i < n; ++i)
  {
    unsigned long long h = mix(i);
    auto pickv = [&](unsigned short bits) { H v = bits_to<H>(bits); return std::isfinite((float) v) ? v : H(1.0f); };
    a[i] = {pickv((unsigned short) h), pickv((unsigned short) (h >> 16))};
    b[i] = {pickv((unsigned short) (h >> 32)), pickv((unsigned short) (h >> 48))};
  }
  cuda::std::complex<H> *da, *db, *dout;
  cudaMalloc(&da, n * sizeof(a[0])); cudaMalloc(&db, n * sizeof(a[0])); cudaMalloc(&dout, n * sizeof(a[0]));
  cudaMemcpy(da, a.data(), n * sizeof(a[0]), cudaMemcpyHostToDevice);
  cudaMemcpy(db, b.data(), n * sizeof(a[0]), cudaMemcpyHostToDevice);
  for (int op = 0; op < NOP; ++op)
  {
    kern<H><<<(n + 255) / 256, 256>>>(op, da, db, dout, n);
    cudaMemcpy(o.data(), dout, n * sizeof(a[0]), cudaMemcpyDeviceToHost);
    for (int side = 0; side < 2; ++side)
    {
      double mx = 0; long nonfin = 0, zero = 0, big = 0; int worst = -1;
      for (int i = 0; i < n; ++i)
      {
        __complex128 qa, qb;
        __real__ qa = (float) a[i].real(); __imag__ qa = (float) a[i].imag();
        __real__ qb = (float) b[i].real(); __imag__ qb = (float) b[i].imag();
        if (op == DIV && crealq(qb) == 0 && cimagq(qb) == 0) continue;
        const __complex128 r = qref(op, qa, qb);
        const __float128 rr = crealq(r), ri = cimagq(r), mag = sqrtq(rr * rr + ri * ri);
        const cuda::std::complex<H> g = side ? o[i] : apply<H>(op, a[i], b[i]);
        const float gr = (float) g.real(), gi = (float) g.imag();
        if (!(mag < (__float128) maxv * 0.99Q) || !finiteq(rr) || !finiteq(ri)) continue; // result overflows: skip
        if (mag < (__float128) minv) continue; // subnormal results: skip
        if (!std::isfinite(gr) || !std::isfinite(gi)) { ++nonfin; worst = i; continue; }
        if (gr == 0 && gi == 0) { ++zero; worst = i; continue; }
        const __float128 dr = gr - rr, di = gi - ri;
        const double e = (double) (sqrtq(dr * dr + di * di) / mag / eps);
        if (e > 8) ++big;
        if (e > mx) { mx = e; if (!nonfin && !zero) worst = i; }
      }
      printf("%s %-4s %s: max %9.1f eps, >8 eps %6ld, spurious inf/nan %6ld, zero %5ld", name, opn[op], side ? "device" : "host  ", mx, big, nonfin, zero);
      if (worst >= 0 && (mx > 8 || nonfin || zero))
      {
        const cuda::std::complex<H> g = side ? o[worst] : apply<H>(op, a[worst], b[worst]);
        printf("  e.g. a=(%g,%g) b=(%g,%g) -> (%g,%g)", (float) a[worst].real(), (float) a[worst].imag(), (float) b[worst].real(), (float) b[worst].imag(), (float) g.real(), (float) g.imag());
      }
      printf("\n");
    }
  }
  cudaFree(da); cudaFree(db); cudaFree(dout);
}

int main()
{
  run<__half>("half", 0x1p-10f, 65504.f, 0x1p-14f);
  run<__nv_bfloat16>("bf16", 0x1p-7f, 3.3895314e38f, 0x1p-126f);
  return 0;
}
