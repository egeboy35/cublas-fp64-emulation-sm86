// cuBLAS FP64 emulation (EAGER) vs native-double Dgemm, on uniform vs wide-dynamic-range inputs.
// Emulation is documented as approximate, so the question is whether EAGER ever diverges from the
// native path in a way that looks like a correctness failure rather than expected lower precision.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
static double maxrel(const std::vector<double>&a,const std::vector<double>&b){
  double e=0; for(size_t i=0;i<a.size();++i){ double d=fabs(a[i]-b[i]); double r=d/(fabs(b[i])+1e-300); if(r>e)e=r; } return e;
}
static void gemm(cublasHandle_t h,int n,const double*dA,const double*dB,double*dC){
  double one=1,zero=0; cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,n,n,&one,dA,n,dB,n,&zero,dC,n); cudaDeviceSynchronize();
}
int main(){
  cublasHandle_t h; cublasCreate(&h);
  printf("cuBLAS FP64 emulation (EAGER) vs native Dgemm\n");
  std::mt19937_64 rng(3); std::uniform_real_distribution<double> U(-1,1); std::uniform_int_distribution<int> E(-200,200);
  int n=128;
  for(int mode=0;mode<2;++mode){ // 0 uniform, 1 wide dynamic range
    std::vector<double> A((size_t)n*n),B((size_t)n*n);
    for(auto&x:A)x=U(rng)*(mode?ldexp(1.0,E(rng)):1.0);
    for(auto&x:B)x=U(rng)*(mode?ldexp(1.0,E(rng)):1.0);
    double *dA,*dB,*dC; cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dB,8*(size_t)n*n);cudaMalloc(&dC,8*(size_t)n*n);
    cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);cudaMemcpy(dB,B.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
    cublasSetEmulationStrategy(h,CUBLAS_EMULATION_STRATEGY_DEFAULT);
    gemm(h,n,dA,dB,dC); std::vector<double> Cnat((size_t)n*n); cudaMemcpy(Cnat.data(),dC,8*(size_t)n*n,cudaMemcpyDeviceToHost);
    cublasSetEmulationStrategy(h,CUBLAS_EMULATION_STRATEGY_EAGER);
    gemm(h,n,dA,dB,dC); std::vector<double> Cemu((size_t)n*n); cudaMemcpy(Cemu.data(),dC,8*(size_t)n*n,cudaMemcpyDeviceToHost);
    printf("  mode=%s  max_rel(emu vs native)=%.3e\n",mode?"wide ":"unif ",maxrel(Cemu,Cnat));
    cudaFree(dA);cudaFree(dB);cudaFree(dC);
  }
  return 0;
}
