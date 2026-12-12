// E23b: directed-rounding operations of cuda::fp64emu (__dadd_rz/ru/rd/rn, __dsub_*, __dmul_*, __ddiv_*, __dsqrt_*,
// __fma_*) against the native CUDA double intrinsics with the same names, on the device. Accuracy high must be
// bit-exact. Build with -fmad=false.
#include <cuda/fpemu>

#include <cmath>
#include <cstdint>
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

using u64 = std::uint64_t;
__host__ __device__ inline u64 dbits(double d) { u64 u; memcpy(&u, &d, 8); return u; }
static double bitsd(u64 u) { double d; memcpy(&d, &u, 8); return d; }

struct Res { unsigned long long bad[24]; int first[24]; u64 got[24], ref[24]; };

__device__ inline void cmp(Res* r, int k, int i, double g, double e)
{
  const u64 gb = dbits(g), eb = dbits(e);
  const bool nan_g = (gb & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL, nan_e = (eb & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
  if (gb == eb || (nan_g && nan_e)) return;
  if (atomicAdd(&r->bad[k], 1ULL) == 0) { r->first[k] = i; r->got[k] = gb; r->ref[k] = eb; }
}

__global__ void k_directed(const double* A, const double* B, const double* C, int n, Res* r)
{
  using E = cuda::fp64emu;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    const double a = A[i], b = B[i], c = C[i];
    const E ea{a}, eb{b}, ec{c};
    cmp(r, 0, i, (double) __dadd_rn(ea, eb), __dadd_rn(a, b));
    cmp(r, 1, i, (double) __dadd_rz(ea, eb), __dadd_rz(a, b));
    cmp(r, 2, i, (double) __dadd_ru(ea, eb), __dadd_ru(a, b));
    cmp(r, 3, i, (double) __dadd_rd(ea, eb), __dadd_rd(a, b));
    cmp(r, 4, i, (double) __dsub_rn(ea, eb), __dsub_rn(a, b));
    cmp(r, 5, i, (double) __dsub_rz(ea, eb), __dsub_rz(a, b));
    cmp(r, 6, i, (double) __dsub_ru(ea, eb), __dsub_ru(a, b));
    cmp(r, 7, i, (double) __dsub_rd(ea, eb), __dsub_rd(a, b));
    cmp(r, 8, i, (double) __dmul_rn(ea, eb), __dmul_rn(a, b));
    cmp(r, 9, i, (double) __dmul_rz(ea, eb), __dmul_rz(a, b));
    cmp(r, 10, i, (double) __dmul_ru(ea, eb), __dmul_ru(a, b));
    cmp(r, 11, i, (double) __dmul_rd(ea, eb), __dmul_rd(a, b));
    cmp(r, 12, i, (double) __ddiv_rn(ea, eb), __ddiv_rn(a, b));
    cmp(r, 13, i, (double) __ddiv_rz(ea, eb), __ddiv_rz(a, b));
    cmp(r, 14, i, (double) __ddiv_ru(ea, eb), __ddiv_ru(a, b));
    cmp(r, 15, i, (double) __ddiv_rd(ea, eb), __ddiv_rd(a, b));
    cmp(r, 16, i, (double) __dsqrt_rn(ea), __dsqrt_rn(a));
    cmp(r, 17, i, (double) __dsqrt_rz(ea), __dsqrt_rz(a));
    cmp(r, 18, i, (double) __dsqrt_ru(ea), __dsqrt_ru(a));
    cmp(r, 19, i, (double) __dsqrt_rd(ea), __dsqrt_rd(a));
    cmp(r, 20, i, (double) __fma_rn(ea, eb, ec), __fma_rn(a, b, c));
    cmp(r, 21, i, (double) __fma_rz(ea, eb, ec), __fma_rz(a, b, c));
    cmp(r, 22, i, (double) __fma_ru(ea, eb, ec), __fma_ru(a, b, c));
    cmp(r, 23, i, (double) __fma_rd(ea, eb, ec), __fma_rd(a, b, c));
  }
}

int main()
{
  static const char* names[24] = {"__dadd_rn", "__dadd_rz", "__dadd_ru", "__dadd_rd", "__dsub_rn", "__dsub_rz", "__dsub_ru", "__dsub_rd",
                                  "__dmul_rn", "__dmul_rz", "__dmul_ru", "__dmul_rd", "__ddiv_rn", "__ddiv_rz", "__ddiv_ru", "__ddiv_rd",
                                  "__dsqrt_rn", "__dsqrt_rz", "__dsqrt_ru", "__dsqrt_rd", "__fma_rn", "__fma_rz", "__fma_ru", "__fma_rd"};
  std::mt19937_64 rng(99);
  const int n = 6000000;
  std::vector<double> A(n), B(n), C(n);
  auto rd = [&](int mode) -> double {
    const u64 r = rng();
    switch (mode)
    {
      case 0: return bitsd(r);
      case 1: return bitsd((r & 0x800FFFFFFFFFFFFFULL) | ((u64) (rng() % 3) << 52));
      case 2: return bitsd((r & 0x800FFFFFFFFFFFFFULL) | ((u64) (0x7FC + rng() % 3) << 52));
      case 3: return std::ldexp((double) (int64_t) (r >> 11) / 9007199254740992.0, (int) (rng() % 120) - 60);
      default: { const double s[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 1.0, 1.7976931348623157e308, 2.2250738585072014e-308, 4.9406564584124654e-324, 3.0};
                 return s[rng() % 10] * ((rng() & 1) ? 1.0 : -1.0); }
    }
  };
  for (int i = 0; i < n; ++i)
  {
    A[i] = rd((int) (rng() % 5)); B[i] = rd((int) (rng() % 5)); C[i] = rd((int) (rng() % 5));
    const int t = (int) (rng() % 10);
    if (t == 0) { A[i] = rd(3); B[i] = rd(3); C[i] = -(A[i] * B[i]); }                      // fma cancellation
    if (t == 1) { A[i] = rd(3); B[i] = -std::nextafter(A[i], (rng() & 1) ? INFINITY : -INFINITY); } // add cancellation
    if (t == 2) { A[i] = rd(3); const double u = std::nextafter(std::fabs(A[i]), INFINITY) - std::fabs(A[i]); B[i] = u * 0.5 * ((rng() & 1) ? 1 : -1); } // ties
    if (t == 3) { A[i] = std::ldexp(rd(3), -540 + (int) (rng() % 30)); B[i] = std::ldexp(rd(3), -540 + (int) (rng() % 30)); } // subnormal products
    if (t == 4) { A[i] = std::ldexp(rd(3), 520 + (int) (rng() % 30)); B[i] = std::ldexp(rd(3), 500 + (int) (rng() % 30)); }  // overflow
    if (t == 5) A[i] = std::fabs(A[i]);
  }
  double *dA, *dB, *dC; Res* r;
  CK(cudaMalloc(&dA, n * 8)); CK(cudaMalloc(&dB, n * 8)); CK(cudaMalloc(&dC, n * 8));
  CK(cudaMemcpy(dA, A.data(), n * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, B.data(), n * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dC, C.data(), n * 8, cudaMemcpyHostToDevice));
  CK(cudaMallocManaged(&r, sizeof(Res))); memset(r, 0, sizeof(Res));
  k_directed<<<1024, 256>>>(dA, dB, dC, n, r);
  CK(cudaDeviceSynchronize());
  int fails = 0;
  for (int k = 0; k < 24; ++k)
  {
    if (r->bad[k])
    {
      ++fails;
      const int i = r->first[k];
      printf("FAIL %-11s %llu of %d wrong; first a=%.17g b=%.17g c=%.17g: got %.17g (0x%016llX) expected %.17g (0x%016llX)\n", names[k],
             r->bad[k], n, A[i], B[i], C[i], bitsd(r->got[k]), (unsigned long long) r->got[k], bitsd(r->ref[k]), (unsigned long long) r->ref[k]);
    }
    else printf("ok   %-11s %d cases bit-exact against the native intrinsic\n", names[k], n);
  }
  printf("# failing: %d of 24\n", fails);
  return 0;
}
