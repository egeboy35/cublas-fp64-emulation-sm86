// Reference FP16 GEMM: cublasGemmEx, FP16 in/out, FP32 compute, default algo (tensor cores allowed).
// usage: hgemm_cublas n reps
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#define CK(x) do{cudaError_t _e=(x); if(_e!=cudaSuccess){printf("CUDA_ERR %s: %s\n",#x,cudaGetErrorString(_e)); exit(1);} }while(0)
#define CB(x) do{cublasStatus_t _s=(x); if(_s!=CUBLAS_STATUS_SUCCESS){printf("CUBLAS_ERR %s: %d\n",#x,(int)_s); exit(1);} }while(0)
__global__ void fill(__half* p, size_t n, unsigned seed){
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) { unsigned h = (unsigned)i * 2654435761u ^ seed; p[i] = __float2half(((h >> 8) & 0xFFFF) / 32768.0f - 1.0f); }
}
int main(int argc, char** argv){
  int n = argc > 1 ? atoi(argv[1]) : 4096, reps = argc > 2 ? atoi(argv[2]) : 20; size_t N = (size_t)n * n;
  __half *A, *B, *C; CK(cudaMalloc(&A, N * 2)); CK(cudaMalloc(&B, N * 2)); CK(cudaMalloc(&C, N * 2));
  fill<<<(N + 255) / 256, 256>>>(A, N, 1); fill<<<(N + 255) / 256, 256>>>(B, N, 2);
  cublasHandle_t h; CB(cublasCreate(&h)); int ver; CB(cublasGetVersion(h, &ver));
  const float one = 1.f, zero = 0.f;
  auto go = [&](){ CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, CUDA_R_16F, n, B, CUDA_R_16F, n, &zero, C, CUDA_R_16F, n,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); };
  for (int w = 0; w < 5; w++) go(); CK(cudaDeviceSynchronize());
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> t(reps);
  for (int r = 0; r < reps; r++) { CK(cudaEventRecord(a)); go(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t[r], a, b)); }
  std::sort(t.begin(), t.end());
  printf("cublasGemmEx_fp16_fp32acc,cublas=%d,n=%d,median_ms=%.3f,tflops=%.2f\n", ver, n, t[reps / 2], 2.0 * n * (double)n * n / (t[reps / 2] * 1e9));
  return 0;
}
