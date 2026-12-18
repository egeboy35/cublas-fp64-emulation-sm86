// Diagnostic for cusolverDnXgeev (non-symmetric eigensolver, new in 12.4): does it reject valid inputs?
// Earlier it returned INVALID_VALUE for n>=16. Capture bufferSize status AND solve status separately to
// tell a real library limitation from a caller error. Real double A, complex W and right vectors.
#include <cusolverDn.h>
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <vector>
int main(){
  cusolverDnHandle_t sh; cusolverDnCreate(&sh);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (Xgeev diagnostic)\n",ver);
  std::mt19937_64 rng(7); std::uniform_real_distribution<double> U(-1,1);
  for(int n : {4,8,12,16,24,32,64}){
    std::vector<double> A((size_t)n*n); for(auto&x:A)x=U(rng);
    double* dA; cudaMalloc(&dA,8*(size_t)n*n); cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
    cuDoubleComplex* dW; cudaMalloc(&dW,16*(size_t)n);
    cuDoubleComplex* dVR; cudaMalloc(&dVR,16*(size_t)n*n);
    int* di; cudaMalloc(&di,4);
    cusolverDnParams_t p; cusolverDnCreateParams(&p);
    size_t wd=0,wh=0;
    cusolverStatus_t sb=cusolverDnXgeev_bufferSize(sh,p,CUSOLVER_EIG_MODE_NOVECTOR,CUSOLVER_EIG_MODE_VECTOR,
      (int64_t)n,CUDA_R_64F,dA,n,CUDA_C_64F,dW,CUDA_C_64F,nullptr,n,CUDA_C_64F,dVR,n,CUDA_C_64F,&wd,&wh);
    void* bd; cudaMalloc(&bd,wd?wd:1); std::vector<char> bh(wh?wh:1);
    cusolverStatus_t st=cusolverDnXgeev(sh,p,CUSOLVER_EIG_MODE_NOVECTOR,CUSOLVER_EIG_MODE_VECTOR,
      (int64_t)n,CUDA_R_64F,dA,n,CUDA_C_64F,dW,CUDA_C_64F,nullptr,n,CUDA_C_64F,dVR,n,CUDA_C_64F,
      bd,wd,bh.data(),wh,di);
    cudaDeviceSynchronize(); int info=-99; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
    printf("  n=%4d  bufferSize_status=%d  wd=%zu wh=%zu  solve_status=%d info=%d\n",n,(int)sb,wd,wh,(int)st,info);
    cudaFree(dA);cudaFree(dW);cudaFree(dVR);cudaFree(di);cudaFree(bd);cusolverDnDestroyParams(p);
  }
  return 0;
}
