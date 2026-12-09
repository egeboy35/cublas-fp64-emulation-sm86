// Plain DGEMM as a typical user would call it: no emulation API calls in code.
// Emulation is controlled only through environment variables.
// usage: dgemm_plain n reps [gemmex]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#define CK(x) do{cudaError_t _e=(x); if(_e!=cudaSuccess){printf("CUDA_ERR %s: %s\n",#x,cudaGetErrorString(_e)); exit(1);} }while(0)
#define CB(x) do{cublasStatus_t _s=(x); if(_s!=CUBLAS_STATUS_SUCCESS){printf("CUBLAS_ERR %s: %d\n",#x,(int)_s); exit(1);} }while(0)
int main(int argc, char** argv){
  int n = argc > 1 ? atoi(argv[1]) : 4096, reps = argc > 2 ? atoi(argv[2]) : 5;
  bool ex = argc > 3 && !strcmp(argv[3], "gemmex");
  size_t N = (size_t)n * n; std::mt19937_64 g(3); std::uniform_real_distribution<double> u(-1, 1);
  std::vector<double> h(N); for (auto& x : h) x = u(g);
  double *A, *B, *C; CK(cudaMalloc(&A, N * 8)); CK(cudaMalloc(&B, N * 8)); CK(cudaMalloc(&C, N * 8));
  CK(cudaMemcpy(A, h.data(), N * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(B, h.data(), N * 8, cudaMemcpyHostToDevice));
  cublasHandle_t hd; CB(cublasCreate(&hd));
  cublasMath_t mm; CB(cublasGetMathMode(hd, &mm)); cublasEmulationStrategy_t st; CB(cublasGetEmulationStrategy(hd, &st));
  int ver; CB(cublasGetVersion(hd, &ver));
  const double one = 1, zero = 0;
  auto run = [&](){
    if (ex) CB(cublasGemmEx(hd, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, CUDA_R_64F, n, B, CUDA_R_64F, n, &zero, C, CUDA_R_64F, n,
                            CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT));
    else CB(cublasDgemm(hd, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, n, B, n, &zero, C, n));
  };
  run(); CK(cudaDeviceSynchronize());
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> t(reps);
  for (int r = 0; r < reps; r++) { CK(cudaEventRecord(a)); run(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t[r], a, b)); }
  std::sort(t.begin(), t.end());
  const char* e1 = getenv("CUBLAS_EMULATE_DOUBLE_PRECISION"); const char* e2 = getenv("CUBLAS_EMULATION_STRATEGY");
  printf("cublas=%d,n=%d,api=%s,env_EMULATE_DOUBLE=%s,env_STRATEGY=%s,handle_mathmode=%d,handle_strategy=%d,median_ms=%.3f,gflops=%.1f\n",
         ver, n, ex ? "gemmEx_64F_EMULATED" : "dgemm", e1 ? e1 : "-", e2 ? e2 : "-", (int)mm, (int)st, t[reps / 2],
         2.0 * n * (double)n * n / (t[reps / 2] * 1e6));
  return 0;
}
