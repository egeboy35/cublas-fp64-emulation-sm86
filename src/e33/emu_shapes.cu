// cuBLAS FP64 fixed-point emulation vs native FP64 across shapes, transpose combinations and mantissa bit counts.
// Well-conditioned random A, B in [-1,1]. Emulation (EAGER strategy) should reproduce native cublasDgemm closely.
// Report max elementwise |emu - native| / (|native| + 1) and NaN/Inf. A large deviation or NaN with status 0 is a
// silent wrong-result bug in the emulated path.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937_64 rng(2024);
static double U() { return std::uniform_real_distribution<double>(-1, 1)(rng); }
static int tests = 0, flagged = 0;

static double* up(const std::vector<double>& h)
{
  double* d;
  cudaMalloc(&d, h.size() * sizeof(double));
  cudaMemcpy(d, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice);
  return d;
}

static std::vector<double> rnd(size_t n)
{
  std::vector<double> v(n);
  for (auto& x : v) x = U();
  return v;
}

int main()
{
  cublasHandle_t emu, nat;
  cublasCreate(&emu);
  cublasCreate(&nat);
  cublasSetMathMode(emu, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
  cublasSetEmulationStrategy(emu, CUBLAS_EMULATION_STRATEGY_EAGER);
  int ver = 0;
  cublasGetVersion(nat, &ver);
  printf("cuBLAS %d\n", ver);

  struct Shape { int m, n, k; };
  std::vector<Shape> shapes = {{64, 64, 64}, {129, 65, 1000}, {257, 129, 1}, {1000, 8, 8}, {8, 1000, 8},
                               {8, 8, 1000}, {512, 512, 512}, {1, 1, 4096}, {2048, 16, 2048}, {33, 33, 33},
                               {100, 200, 300}, {300, 200, 100}};
  cublasOperation_t ops[2] = {CUBLAS_OP_N, CUBLAS_OP_T};
  const char* on[2] = {"N", "T"};
  int bits_list[4] = {0, 53, 40, 26}; // 0 = default (no fixed mantissa control)

  const double one = 1, zero = 0;
  for (auto s : shapes)
    for (int ta = 0; ta < 2; ++ta)
      for (int tb = 0; tb < 2; ++tb)
        for (int bi = 0; bi < 4; ++bi)
        {
          int bits = bits_list[bi];
          if (bits)
          {
            cublasSetFixedPointEmulationMantissaControl(emu, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
            cublasSetFixedPointEmulationMaxMantissaBitCount(emu, bits);
          }
          else
          {
            cublasSetFixedPointEmulationMantissaControl(emu, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC);
          }
          // op(A) is m x k, op(B) is k x n
          int ar = (ops[ta] == CUBLAS_OP_N) ? s.m : s.k;
          int ac = (ops[ta] == CUBLAS_OP_N) ? s.k : s.m;
          int br = (ops[tb] == CUBLAS_OP_N) ? s.k : s.n;
          int bc = (ops[tb] == CUBLAS_OP_N) ? s.n : s.k;
          auto A = rnd((size_t) ar * ac), B = rnd((size_t) br * bc);
          double *dA = up(A), *dB = up(B), *dCe, *dCn;
          cudaMalloc(&dCe, sizeof(double) * s.m * s.n);
          cudaMalloc(&dCn, sizeof(double) * s.m * s.n);
          auto se = cublasDgemm(emu, ops[ta], ops[tb], s.m, s.n, s.k, &one, dA, ar, dB, br, &zero, dCe, s.m);
          auto sn = cublasDgemm(nat, ops[ta], ops[tb], s.m, s.n, s.k, &one, dA, ar, dB, br, &zero, dCn, s.m);
          cudaDeviceSynchronize();
          std::vector<double> Ce(s.m * s.n), Cn(s.m * s.n);
          cudaMemcpy(Ce.data(), dCe, sizeof(double) * s.m * s.n, cudaMemcpyDeviceToHost);
          cudaMemcpy(Cn.data(), dCn, sizeof(double) * s.m * s.n, cudaMemcpyDeviceToHost);
          double worst = 0;
          bool nan = false;
          for (size_t i = 0; i < Ce.size(); ++i)
          {
            if (std::isnan(Ce[i]) || std::isinf(Ce[i])) nan = true;
            double rel = std::fabs(Ce[i] - Cn[i]) / (std::fabs(Cn[i]) + 1.0);
            if (rel > worst) worst = rel;
          }
          ++tests;
          // default/53-bit emulation should match native to ~1e-13; reduced mantissa is allowed to be looser,
          // flag only gross errors there
          double tol = (bits == 0 || bits >= 53) ? 1e-11 : (bits >= 40 ? 1e-6 : 1e-2);
          if (se != 0 || sn != 0 || nan || worst > tol)
          {
            ++flagged;
            if (flagged <= 60)
              printf("FLAG m=%4d n=%4d k=%4d %s%s bits=%2d: status emu=%d nat=%d worstrel=%.3g%s\n", s.m, s.n, s.k,
                     on[ta], on[tb], bits, (int) se, (int) sn, worst, nan ? " NAN" : "");
          }
          cudaFree(dA); cudaFree(dB); cudaFree(dCe); cudaFree(dCn);
        }
  printf("cuda: %s\ntests %d flagged %d\n", cudaGetErrorString(cudaDeviceSynchronize()), tests, flagged);
  return 0;
}
