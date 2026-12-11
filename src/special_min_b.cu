// Companion to special_min.cu: the special values are in B instead of A.
// B(0,0)=+Inf, B(0,1)=-Inf, B(0,2)=NaN; all other entries of A and B in [0.5, 1).
// Expected (IEEE): column 0 of C = +Inf, column 1 = -Inf, column 2 = NaN, other columns finite.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define CB(x) do{cublasStatus_t _s=(x); if(_s!=CUBLAS_STATUS_SUCCESS){printf("CUBLAS_ERR %s: %d\n",#x,(int)_s); exit(1);} }while(0)
int main(int argc, char** argv){
  int n = argc > 1 ? atoi(argv[1]) : 256; size_t N = (size_t)n * n;
  std::mt19937_64 g(1); std::uniform_real_distribution<double> u(0.5, 1.0);
  std::vector<double> A(N), B(N), C(N);
  for (auto& x : A) x = u(g); for (auto& x : B) x = u(g);
  B[0] = INFINITY; B[(size_t)n] = -INFINITY; B[2 * (size_t)n] = NAN;   // row 0 of columns 0, 1, 2
  double *dA, *dB, *dC; cudaMalloc(&dA, N * 8); cudaMalloc(&dB, N * 8); cudaMalloc(&dC, N * 8);
  cudaMemcpy(dA, A.data(), N * 8, cudaMemcpyHostToDevice); cudaMemcpy(dB, B.data(), N * 8, cudaMemcpyHostToDevice);
  int ver; { cublasHandle_t t; CB(cublasCreate(&t)); CB(cublasGetVersion(t, &ver)); cublasDestroy(t); }
  const double one = 1, zero = 0;
  for (int bits : {0, 55, 31}) {
    cublasHandle_t h; CB(cublasCreate(&h));
    CB(cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
    CB(cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER));
    if (bits) { CB(cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
                CB(cublasSetFixedPointEmulationMaxMantissaBitCount(h, bits)); }
    CB(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n));
    cudaMemcpy(C.data(), dC, N * 8, cudaMemcpyDeviceToHost);
    size_t c0 = 0, c1 = 0, c2 = 0, other = 0;
    for (int i = 0; i < n; i++) { c0 += std::isinf(C[i]) && C[i] > 0; c1 += std::isinf(C[n + i]) && C[n + i] < 0; c2 += std::isnan(C[2 * (size_t)n + i]); }
    for (size_t k = 3 * (size_t)n; k < N; k++) other += !std::isfinite(C[k]);
    printf("cublas=%d,n=%d,%s,C(0,0)=%g,C(0,1)=%g,C(0,2)=%g,col0_plusInf=%zu/%d,col1_minusInf=%zu/%d,col2_NaN=%zu/%d,other_nonfinite=%zu\n",
           ver, n, bits ? (bits == 55 ? "emu_eager_fixed55" : "emu_eager_fixed31") : "emu_eager_dynamic", C[0], C[n], C[2 * (size_t)n], c0, n, c1, n, c2, n, other);
    cublasDestroy(h);
  }
  return 0;
}
