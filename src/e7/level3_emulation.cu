// E12: BLAS Level-3 contract under FP64 emulation math mode. The triangle a routine must not read is NaN,
// the triangle of C it must not write holds 777. Compare values with the native run of the same library.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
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
    if (c.bits) { CB(cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
                  CB(cublasSetFixedPointEmulationMaxMantissaBitCount(h, c.bits)); }
  }
  return h;
}
using Vec = std::vector<double>;
static std::mt19937_64 g(11);
static Vec rnd(size_t n, double lo, double hi) { std::uniform_real_distribution<double> u(lo, hi); Vec v(n); for (auto& x : v) x = u(g); return v; }
static double* up(const Vec& h) { double* d; CK(cudaMalloc(&d, h.size() * 8)); CK(cudaMemcpy(d, h.data(), h.size() * 8, cudaMemcpyHostToDevice)); return d; }
static Vec down(double* d, size_t n) { Vec h(n); CK(cudaMemcpy(h.data(), d, n * 8, cudaMemcpyDeviceToHost)); return h; }

// Checks: entries of the lower triangle (incl. diagonal) vs reference, upper strictly untouched (777).
struct Res { size_t nonfinite = 0, upper_changed = 0; double rel = 0; };
static Res check_lower(const Vec& C, const Vec& ref, int n)
{
  Res r; double mx = 0; for (int j = 0; j < n; j++) for (int i = j; i < n; i++) mx = std::max(mx, fabs(ref[i + (size_t)j * n]));
  for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
    double x = C[i + (size_t)j * n];
    if (i < j) { r.upper_changed += (x != 777.0); continue; }
    if (!std::isfinite(x)) { r.nonfinite++; continue; }
    r.rel = std::max(r.rel, fabs(x - ref[i + (size_t)j * n]) / mx);
  }
  return r;
}
static Res check_full(const Vec& C, const Vec& ref)
{
  Res r; double mx = 0; for (double v : ref) mx = std::max(mx, fabs(v));
  for (size_t i = 0; i < C.size(); i++) { if (!std::isfinite(C[i])) { r.nonfinite++; continue; } r.rel = std::max(r.rel, fabs(C[i] - ref[i]) / mx); }
  return r;
}
static void show(const char* t, const Cfg& c, cublasStatus_t s, const Res& r)
{
  printf("  %-36s %-8s status %d  nonfinite %-6zu upper_written %-6zu max rel diff vs native %.3g\n", t, c.name, (int)s, r.nonfinite, r.upper_changed, r.rel);
}

int main(int argc, char** argv)
{
  const int n = argc > 1 ? atoi(argv[1]) : 256; const size_t N = (size_t)n * n;
  int ver; { cublasHandle_t t; CB(cublasCreate(&t)); CB(cublasGetVersion(t, &ver)); cublasDestroy(t); }
  printf("# cuBLAS %d, n = %d\n", ver, n);
  const double one = 1, zero = 0, nan = NAN;
  Vec A = rnd(N, -1, 1), B = rnd(N, -1, 1);
  Vec Ctri(N); for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) Ctri[i + (size_t)j * n] = (i < j) ? 777.0 : nan;
  Vec Asym = A; for (int j = 0; j < n; j++) for (int i = 0; i < j; i++) Asym[i + (size_t)j * n] = nan;       // upper not referenced
  Vec Atri = Asym; for (int i = 0; i < n; i++) Atri[i + (size_t)i * n] = n + 1.0;                           // well conditioned
  Vec AtriU = Atri; for (int i = 0; i < n; i++) AtriU[i + (size_t)i * n] = nan;                              // unit diag: diag not referenced
  for (auto& x : AtriU) if (std::isfinite(x)) x /= n;                                                         // keep unit-diag solve stable
  Vec refs[16]; int r = 0;
  for (auto& c : cfgs) {
    cublasHandle_t h = make(c); r = 0; cublasStatus_t s; Vec out; Res res;
    double *dA = up(A), *dB = up(B), *dC;
    // DSYRK lower: C = A A^T
    dC = up(Ctri); s = cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, dA, n, &zero, dC, n);
    out = down(dC, N); if (c.emu == 0) refs[r] = out; show("DSYRK lower, beta=0, C lower NaN", c, s, check_lower(out, refs[r], n)); r++; cudaFree(dC);
    // DSYR2K lower
    dC = up(Ctri); s = cublasDsyr2k(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, dA, n, dB, n, &zero, dC, n);
    out = down(dC, N); if (c.emu == 0) refs[r] = out; show("DSYR2K lower, beta=0, C lower NaN", c, s, check_lower(out, refs[r], n)); r++; cudaFree(dC);
    // DSYMM left lower, A upper = NaN
    double* dAs = up(Asym); dC = up(Vec(N, nan));
    s = cublasDsymm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, n, n, &one, dAs, n, dB, n, &zero, dC, n);
    out = down(dC, N); if (c.emu == 0) refs[r] = out; show("DSYMM left lower, A upper NaN", c, s, check_full(out, refs[r])); r++; cudaFree(dC);
    // DTRMM left lower non-unit (out of place)
    double* dAt = up(Atri); dC = up(Vec(N, nan));
    s = cublasDtrmm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n, &one, dAt, n, dB, n, dC, n);
    out = down(dC, N); if (c.emu == 0) refs[r] = out; show("DTRMM left lower non-unit, A upper NaN", c, s, check_full(out, refs[r])); r++; cudaFree(dC);
    // DTRMM unit diag: diag NaN
    double* dAu = up(AtriU); dC = up(Vec(N, nan));
    s = cublasDtrmm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, n, &one, dAu, n, dB, n, dC, n);
    out = down(dC, N); if (c.emu == 0) refs[r] = out; show("DTRMM unit diag, diag and upper NaN", c, s, check_full(out, refs[r])); r++; cudaFree(dC);
    // DTRSM left lower non-unit, in place
    dC = up(B); s = cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, n, &one, dAt, n, dC, n);
    out = down(dC, N); if (c.emu == 0) refs[r] = out; show("DTRSM left lower non-unit, A upper NaN", c, s, check_full(out, refs[r])); r++; cudaFree(dC);
    // DTRSM unit diag
    dC = up(B); s = cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, n, &one, dAu, n, dC, n);
    out = down(dC, N); if (c.emu == 0) refs[r] = out; show("DTRSM unit diag, diag and upper NaN", c, s, check_full(out, refs[r])); r++; cudaFree(dC);
    // GemmEx with the emulated compute type (native config: plain 64F), beta=0, C NaN
    dC = up(Vec(N, nan));
    s = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, CUDA_R_64F, n, dB, CUDA_R_64F, n, &zero, dC, CUDA_R_64F, n,
                     c.emu ? CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT : CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
    out = down(dC, N); if (c.emu == 0) refs[r] = out; show("GemmEx (emulated compute type), C NaN", c, s, check_full(out, refs[r])); r++; cudaFree(dC);
    // DgemmBatched (pointer arrays), 4 x same problem, beta=0, C NaN
    { double* dCs[4]; const double *pa[4], *pb[4]; for (int b = 0; b < 4; b++) { dCs[b] = up(Vec(N, nan)); pa[b] = dA; pb[b] = dB; }
      const double** dpa; const double** dpb; double** dpc;
      CK(cudaMalloc(&dpa, sizeof pa)); CK(cudaMalloc(&dpb, sizeof pb)); CK(cudaMalloc(&dpc, sizeof dCs));
      CK(cudaMemcpy(dpa, pa, sizeof pa, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dpb, pb, sizeof pb, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dpc, dCs, sizeof dCs, cudaMemcpyHostToDevice));
      s = cublasDgemmBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dpa, n, dpb, n, &zero, dpc, n, 4);
      Res worst; for (int b = 0; b < 4; b++) { out = down(dCs[b], N); if (c.emu == 0 && b == 0) refs[r] = out; Res t = check_full(out, refs[r]);
        worst.nonfinite += t.nonfinite; worst.rel = std::max(worst.rel, t.rel); cudaFree(dCs[b]); }
      show("DgemmBatched x4, beta=0, C NaN", c, s, worst); r++; cudaFree(dpa); cudaFree(dpb); cudaFree(dpc); }
    cudaFree(dA); cudaFree(dB); cudaFree(dAs); cudaFree(dAt); cudaFree(dAu); cublasDestroy(h);
  }
  return 0;
}
