// E7: does FP64 fixed-point emulation in cuBLAS keep BLAS semantics? Native vs EAGER dynamic vs EAGER fixed-55.
// Run the same binary against cuBLAS 13.6.0.2 and 13.11.0.59 with LD_LIBRARY_PATH.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { printf("CUDA_ERR %s: %s\n", #x, cudaGetErrorString(_e)); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { printf("CUBLAS_ERR %s: %d\n", #x, (int)_s); exit(1); } } while (0)

struct Cfg { const char* name; int emu; int bits; };
static const Cfg cfgs[] = {{"native", 0, 0}, {"dynamic", 1, 0}, {"fixed55", 1, 55}};

static cublasHandle_t make(const Cfg& c)
{
  cublasHandle_t h; CB(cublasCreate(&h));
  if (c.emu) {
    CB(cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
    CB(cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER));
    if (c.bits) {
      CB(cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
      CB(cublasSetFixedPointEmulationMaxMantissaBitCount(h, c.bits));
    }
  }
  return h;
}

using Vec = std::vector<double>;
struct Call {
  cublasOperation_t ta = CUBLAS_OP_N, tb = CUBLAS_OP_N;
  int m, n, k, lda, ldb, ldc, batch = 1;
  long long sA = 0, sB = 0, sC = 0;
  double alpha = 1, beta = 0;
};

static cublasStatus_t gemm(const Cfg& c, const Call& p, const Vec& A, const Vec& B, Vec& C)
{
  double *dA, *dB, *dC;
  CK(cudaMalloc(&dA, std::max<size_t>(A.size(), 1) * 8)); CK(cudaMalloc(&dB, std::max<size_t>(B.size(), 1) * 8));
  CK(cudaMalloc(&dC, std::max<size_t>(C.size(), 1) * 8));
  if (A.size()) CK(cudaMemcpy(dA, A.data(), A.size() * 8, cudaMemcpyHostToDevice));
  if (B.size()) CK(cudaMemcpy(dB, B.data(), B.size() * 8, cudaMemcpyHostToDevice));
  if (C.size()) CK(cudaMemcpy(dC, C.data(), C.size() * 8, cudaMemcpyHostToDevice));
  cublasHandle_t h = make(c);
  cublasStatus_t s;
  if (p.batch == 1)
    s = cublasDgemm(h, p.ta, p.tb, p.m, p.n, p.k, &p.alpha, dA, p.lda, dB, p.ldb, &p.beta, dC, p.ldc);
  else
    s = cublasDgemmStridedBatched(h, p.ta, p.tb, p.m, p.n, p.k, &p.alpha, dA, p.lda, p.sA, dB, p.ldb, p.sB, &p.beta,
                                  dC, p.ldc, p.sC, p.batch);
  CK(cudaDeviceSynchronize());
  if (C.size()) CK(cudaMemcpy(C.data(), dC, C.size() * 8, cudaMemcpyDeviceToHost));
  cublasDestroy(h); cudaFree(dA); cudaFree(dB); cudaFree(dC);
  return s;
}

static std::mt19937_64 g(7);
static Vec rnd(size_t n, double lo = 0.5, double hi = 1.0)
{
  std::uniform_real_distribution<double> u(lo, hi); Vec v(n); for (auto& x : v) x = u(g); return v;
}
static size_t nonfinite(const Vec& v) { size_t c = 0; for (double x : v) c += !std::isfinite(x); return c; }
static bool same_bits(double a, double b) { return memcmp(&a, &b, 8) == 0; }

// Reference in long double; returns error in units of 2^-53 * sum|alpha a b| (+ |beta c|), max over finite entries.
static double max_err(const Call& p, const Vec& A, const Vec& B, const Vec& C0, const Vec& C, int bt = 0)
{
  double worst = 0;
  for (int j = 0; j < p.n; j++)
    for (int i = 0; i < p.m; i++) {
      long double s = 0, sc = 0;
      for (int l = 0; l < p.k; l++) {
        double a = p.ta == CUBLAS_OP_N ? A[bt * p.sA + i + (size_t)l * p.lda] : A[bt * p.sA + l + (size_t)i * p.lda];
        double b = p.tb == CUBLAS_OP_N ? B[bt * p.sB + l + (size_t)j * p.ldb] : B[bt * p.sB + j + (size_t)l * p.ldb];
        s += (long double)a * b; sc += fabsl((long double)a * b);
      }
      size_t ci = bt * p.sC + i + (size_t)j * p.ldc;
      long double ref = (long double)p.alpha * s + (p.beta != 0 ? (long double)p.beta * C0[ci] : 0);
      long double scale = fabsl((long double)p.alpha) * sc + (p.beta != 0 ? fabsl((long double)p.beta * C0[ci]) : 0);
      if (scale == 0) scale = 1e-300L;
      double e = (double)(fabsl(C[ci] - ref) / (scale * 0x1p-53L));
      if (!std::isfinite(C[ci])) e = INFINITY;
      if (e > worst) worst = e;
    }
  return worst;
}

static void head(const char* t, const char* expect) { printf("\n[%s] expected: %s\n", t, expect); }

int main(int argc, char** argv)
{
  int ver; { cublasHandle_t t; CB(cublasCreate(&t)); CB(cublasGetVersion(t, &ver)); cublasDestroy(t); }
  const int n = argc > 1 ? atoi(argv[1]) : 256;
  printf("# cuBLAS %d, n = %d\n", ver, n);
  const size_t N = (size_t)n * n;
  Call sq; sq.m = sq.n = sq.k = sq.lda = sq.ldb = sq.ldc = n;

  { // T1: beta = 0 must not read C (BLAS: C need not be set on input)
    head("T1 beta=0, C prefilled with NaN", "no NaN in C, same values as with C=0");
    Vec A = rnd(N), B = rnd(N);
    for (auto& c : cfgs) {
      Vec C(N, NAN), Cz(N, 0.0);
      cublasStatus_t s = gemm(c, sq, A, B, C); gemm(c, sq, A, B, Cz);
      size_t diff = 0; for (size_t i = 0; i < N; i++) diff += !same_bits(C[i], Cz[i]);
      printf("  %-8s status %d  nonfinite %zu/%zu  differs_from_C=0_run %zu  err %.2f\n", c.name, (int)s, nonfinite(C), N, diff,
             max_err(sq, A, B, Vec(N, 0.0), C));
    }
  }
  { // T2: alpha = 0, beta = 1: A and B are not referenced, C unchanged
    head("T2 alpha=0, beta=1, NaN and Inf in A", "C unchanged bit for bit");
    Vec A = rnd(N), B = rnd(N), C0 = rnd(N, -1, 1);
    A[5] = NAN; A[n + 7] = INFINITY;
    Call p = sq; p.alpha = 0; p.beta = 1;
    for (auto& c : cfgs) {
      Vec C = C0; cublasStatus_t s = gemm(c, p, A, B, C);
      size_t diff = 0; for (size_t i = 0; i < N; i++) diff += !same_bits(C[i], C0[i]);
      printf("  %-8s status %d  changed %zu/%zu  nonfinite %zu\n", c.name, (int)s, diff, N, nonfinite(C));
    }
  }
  { // T3: alpha = 0, beta = 0: C = 0
    head("T3 alpha=0, beta=0, C prefilled with NaN", "C all zero");
    Vec A = rnd(N), B = rnd(N);
    Call p = sq; p.alpha = 0; p.beta = 0;
    for (auto& c : cfgs) {
      Vec C(N, NAN); cublasStatus_t s = gemm(c, p, A, B, C);
      size_t nz = 0; for (double x : C) nz += (x != 0.0);
      printf("  %-8s status %d  nonzero %zu/%zu  nonfinite %zu\n", c.name, (int)s, nz, N, nonfinite(C));
    }
  }
  { // T4: leading dimensions larger than the matrix, padding filled with NaN in A and B, sentinel in C
    head("T4 lda=ldb=ldc=n+7, padding of A and B is NaN, padding of C is 12345", "valid region finite and equal to tight run, C padding untouched");
    const int ld = n + 7; Call p = sq; p.lda = p.ldb = p.ldc = ld;
    Vec At = rnd(N), Bt = rnd(N), A((size_t)ld * n, NAN), B((size_t)ld * n, NAN), C0((size_t)ld * n, 12345.0);
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { A[i + (size_t)j * ld] = At[i + (size_t)j * n]; B[i + (size_t)j * ld] = Bt[i + (size_t)j * n]; }
    for (auto& c : cfgs) {
      Vec C = C0; cublasStatus_t s = gemm(c, p, A, B, C);
      Vec Ct(N, 0.0); gemm(c, sq, At, Bt, Ct);
      size_t bad_valid = 0, diff = 0, pad_changed = 0;
      for (int j = 0; j < n; j++) for (int i = 0; i < ld; i++) {
        double x = C[i + (size_t)j * ld];
        if (i < n) { bad_valid += !std::isfinite(x); diff += !same_bits(x, Ct[i + (size_t)j * n]); }
        else pad_changed += !same_bits(x, 12345.0);
      }
      printf("  %-8s status %d  nonfinite_in_valid %zu  differs_from_tight %zu  C_padding_changed %zu\n", c.name, (int)s, bad_valid, diff, pad_changed);
    }
  }
  { // T5: overflow of finite inputs in one row
    head("T5 row 0 of A = 1e300, B = 1e10 (row 0 of C overflows)", "row 0 = +Inf, other rows finite");
    Vec A = rnd(N), B(N, 1e10);
    for (int l = 0; l < n; l++) A[(size_t)l * n] = 1e300;
    for (auto& c : cfgs) {
      Vec C(N, 0.0); cublasStatus_t s = gemm(c, sq, A, B, C);
      size_t pinf = 0, other_bad = 0, nan0 = 0;
      for (int j = 0; j < n; j++) {
        double r0 = C[(size_t)j * n]; pinf += (std::isinf(r0) && r0 > 0); nan0 += std::isnan(r0);
        for (int i = 1; i < n; i++) other_bad += !std::isfinite(C[i + (size_t)j * n]);
      }
      printf("  %-8s status %d  row0 +Inf %zu/%d  row0 NaN %zu  other rows nonfinite %zu\n", c.name, (int)s, pinf, n, nan0, other_bad);
    }
  }
  { // T6: wide exponent range inside one row, exact integer answer
    head("T6 A(0,0)=2^500, B(0,:)=2^-500, every other entry 1", "C(0,j) = n exactly");
    Vec A(N, 1.0), B(N, 1.0);
    A[0] = std::ldexp(1.0, 500);
    for (int j = 0; j < n; j++) B[(size_t)j * n] = std::ldexp(1.0, -500);
    for (auto& c : cfgs) {
      Vec C(N, 0.0); cublasStatus_t s = gemm(c, sq, A, B, C);
      size_t wrong = 0; for (int j = 0; j < n; j++) wrong += (C[(size_t)j * n] != (double)n);
      printf("  %-8s status %d  C(0,0) = %.17g  row 0 wrong %zu/%d\n", c.name, (int)s, C[0], wrong, n);
    }
  }
  for (int E : {64, 200, 500}) { // T7: random wide exponent ranges
    char t[96]; snprintf(t, sizeof t, "T7 entries U(-1,1)*2^k, k uniform in [-%d,%d]", E, E);
    head(t, "dynamic: FP64-level error (few units) or native fallback");
    std::uniform_int_distribution<int> ke(-E, E);
    Vec A = rnd(N, -1, 1), B = rnd(N, -1, 1);
    for (auto& x : A) x = std::ldexp(x, ke(g)); for (auto& x : B) x = std::ldexp(x, ke(g));
    for (auto& c : cfgs) {
      Vec C(N, 0.0); cublasStatus_t s = gemm(c, sq, A, B, C);
      printf("  %-8s status %d  max err %.3g (units of 2^-53 * sum|ab|)  nonfinite %zu\n", c.name, (int)s, max_err(sq, A, B, C, C), nonfinite(C));
    }
  }
  { // T8: subnormal inputs
    head("T8 row 0 of A subnormal (1e-310), B = 1", "row 0 = n * 1e-310 (about 1 ulp)");
    Vec A = rnd(N), B(N, 1.0);
    for (int l = 0; l < n; l++) A[(size_t)l * n] = 1e-310;
    for (auto& c : cfgs) {
      Vec C(N, 0.0); cublasStatus_t s = gemm(c, sq, A, B, C);
      double rel = fabs(C[0] - n * 1e-310) / (n * 1e-310);
      printf("  %-8s status %d  C(0,0) = %.6g  rel err %.3g  max err (all) %.3g\n", c.name, (int)s, C[0], rel, max_err(sq, A, B, C, C));
    }
  }
  { // T9: transposes and rectangular shapes
    head("T9 op(A), op(B) in {N,T}, m=257 n=129 k=1000, and k=1", "error like native");
    for (int k : {1000, 1}) for (int ta = 0; ta < 2; ta++) for (int tb = 0; tb < 2; tb++) {
      Call p; p.m = 257; p.n = 129; p.k = k; p.ta = ta ? CUBLAS_OP_T : CUBLAS_OP_N; p.tb = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
      p.lda = ta ? k : p.m; p.ldb = tb ? p.n : k; p.ldc = p.m; p.alpha = -2; p.beta = 0.5;
      Vec A = rnd((size_t)p.lda * (ta ? p.m : k), -1, 1), B = rnd((size_t)p.ldb * (tb ? k : p.n), -1, 1), C0 = rnd((size_t)p.m * p.n, -1, 1);
      printf("  k=%-4d op %c%c:", k, ta ? 'T' : 'N', tb ? 'T' : 'N');
      for (auto& c : cfgs) { Vec C = C0; cublasStatus_t s = gemm(c, p, A, B, C); printf("  %s %.3g%s", c.name, max_err(p, A, B, C0, C), s ? " (status!)" : ""); }
      printf("\n");
    }
  }
  { // T10: k = 0
    head("T10 k=0", "beta=0: C = 0 even if C was NaN; beta=1: C unchanged");
    Call p = sq; p.k = 0;
    Vec A, B, C0 = rnd(N, -1, 1);
    for (auto& c : cfgs) {
      Vec C(N, NAN); cublasStatus_t s1 = gemm(c, p, A, B, C);
      size_t nz = 0; for (double x : C) nz += (x != 0.0);
      Call q = p; q.beta = 1; Vec D = C0; cublasStatus_t s2 = gemm(c, q, A, B, D);
      size_t ch = 0; for (size_t i = 0; i < N; i++) ch += !same_bits(D[i], C0[i]);
      printf("  %-8s beta=0: status %d nonzero %zu/%zu | beta=1: status %d changed %zu\n", c.name, (int)s1, nz, N, (int)s2, ch);
    }
  }
  { // T11: strided batched, beta = 0, C NaN
    head("T11 DgemmStridedBatched, 8 x (128x128), beta=0, C prefilled with NaN", "no NaN, error like native");
    Call p; p.m = p.n = p.k = p.lda = p.ldb = p.ldc = 128; p.batch = 8; p.sA = p.sB = p.sC = 128 * 128;
    Vec A = rnd(8 * 128 * 128, -1, 1), B = rnd(8 * 128 * 128, -1, 1);
    for (auto& c : cfgs) {
      Vec C(8 * 128 * 128, NAN); cublasStatus_t s = gemm(c, p, A, B, C);
      double w = 0; for (int bt = 0; bt < 8; bt++) w = std::max(w, max_err(p, A, B, Vec(C.size(), 0.0), C, bt));
      printf("  %-8s status %d  nonfinite %zu  max err %.3g\n", c.name, (int)s, nonfinite(C), w);
    }
  }
  { // T12: NaN or Inf in B: only the matching column of C should be affected
    head("T12 B(5,7)=NaN, B(6,9)=+Inf", "column 7 NaN, column 9 +Inf, other columns finite");
    Vec A = rnd(N), B = rnd(N);
    B[5 + (size_t)7 * n] = NAN; B[6 + (size_t)9 * n] = INFINITY;
    for (auto& c : cfgs) {
      Vec C(N, 0.0); cublasStatus_t s = gemm(c, sq, A, B, C);
      size_t c7 = 0, c9 = 0, other = 0;
      for (int i = 0; i < n; i++) { c7 += std::isnan(C[i + (size_t)7 * n]); c9 += (std::isinf(C[i + (size_t)9 * n]) && C[i + (size_t)9 * n] > 0); }
      for (int j = 0; j < n; j++) if (j != 7 && j != 9) for (int i = 0; i < n; i++) other += !std::isfinite(C[i + (size_t)j * n]);
      printf("  %-8s status %d  col7 NaN %zu/%d  col9 +Inf %zu/%d  other nonfinite %zu\n", c.name, (int)s, c7, n, c9, n, other);
    }
  }
  { // T13: signed zero
    head("T13 row 0 of A = -0.0, B > 0, beta=0", "report sign of C(0,:) (native as baseline)");
    Vec A = rnd(N), B = rnd(N);
    for (int l = 0; l < n; l++) A[(size_t)l * n] = -0.0;
    for (auto& c : cfgs) {
      Vec C(N, 0.0); gemm(c, sq, A, B, C);
      size_t neg = 0; for (int j = 0; j < n; j++) neg += std::signbit(C[(size_t)j * n]);
      printf("  %-8s row0 zero with sign bit %zu/%d\n", c.name, neg, n);
    }
  }
  printf("\nDONE\n");
  return 0;
}
