// Minimal reproducer: special values (Inf/NaN) through native vs emulated DGEMM.
// A(0,0)=+Inf, A(1,0)=-Inf, A(2,0)=NaN; all other entries of A and B in [0.5, 1) (nonzero, positive).
// Expected (IEEE): C(0,j)=+Inf, C(1,j)=-Inf, C(2,j)=NaN, other rows finite.
// usage: special_min n
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define CK(x) do{cudaError_t _e=(x); if(_e!=cudaSuccess){printf("CUDA_ERR %s: %s\n",#x,cudaGetErrorString(_e)); exit(1);} }while(0)
#define CB(x) do{cublasStatus_t _s=(x); if(_s!=CUBLAS_STATUS_SUCCESS){printf("CUBLAS_ERR %s: %d\n",#x,(int)_s); exit(1);} }while(0)
int main(int argc, char** argv){
  int n = argc > 1 ? atoi(argv[1]) : 1024; size_t N = (size_t)n * n;
  std::mt19937_64 g(1); std::uniform_real_distribution<double> u(0.5, 1.0);
  std::vector<double> A(N), B(N), C(N);
  for (auto& x : A) x = u(g); for (auto& x : B) x = u(g);
  A[0] = INFINITY; A[1] = -INFINITY; A[2] = NAN;  // column-major: rows 0,1,2 of column 0
  double *dA, *dB, *dC; CK(cudaMalloc(&dA, N * 8)); CK(cudaMalloc(&dB, N * 8)); CK(cudaMalloc(&dC, N * 8));
  CK(cudaMemcpy(dA, A.data(), N * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, B.data(), N * 8, cudaMemcpyHostToDevice));
  int ver; { cublasHandle_t t; CB(cublasCreate(&t)); CB(cublasGetVersion(t, &ver)); cublasDestroy(t); }
  const double one = 1, zero = 0;
  struct Cfg { const char* name; int emu; int bits; int maskNone; };
  Cfg cfgs[] = {{"native", 0, 0, 0}, {"emu_eager_dynamic", 1, 0, 0}, {"emu_eager_fixed55", 1, 55, 0},
                {"emu_eager_fixed55_maskNONE", 1, 55, 1}, {"emu_eager_fixed31", 1, 31, 0}};
  for (auto& c : cfgs) {
    cublasHandle_t h; CB(cublasCreate(&h));
    if (c.emu) {
      CB(cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
      CB(cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER));
      if (c.bits) { CB(cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
                    CB(cublasSetFixedPointEmulationMaxMantissaBitCount(h, c.bits)); }
      if (c.maskNone) CB(cublasSetEmulationSpecialValuesSupport(h, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE));
    }
    CB(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n));
    CK(cudaMemcpy(C.data(), dC, N * 8, cudaMemcpyDeviceToHost));
    size_t pinf = 0, ninf = 0, nan = 0, nonfin_other = 0;
    for (size_t j = 0; j < (size_t)n; j++) {
      double r0 = C[j * n + 0], r1 = C[j * n + 1], r2 = C[j * n + 2];
      if (std::isinf(r0) && r0 > 0) pinf++;
      if (std::isinf(r1) && r1 < 0) ninf++;
      if (std::isnan(r2)) nan++;
      for (size_t i = 3; i < (size_t)n; i++) if (!std::isfinite(C[j * n + i])) nonfin_other++;
    }
    printf("cublas=%d,n=%d,%s,C00=%g,C10=%g,C20=%g,C30=%.6f,row0_plusInf=%zu/%d,row1_minusInf=%zu/%d,row2_NaN=%zu/%d,other_nonfinite=%zu\n",
           ver, n, c.name, C[0], C[1], C[2], C[3], pinf, n, ninf, n, nan, n, nonfin_other);
    cublasDestroy(h);
  }
  return 0;
}
