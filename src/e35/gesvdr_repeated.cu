// Xgesvdr (randomized SVD) with REPEATED singular values at small norm: does its inner SVD/eigenstep
// inherit the deflation bug? Check orthonormality of the returned rank-k U and V columns.
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
static cusolverDnHandle_t sh; static cublasHandle_t cb;
static void buildA(int n,double s,std::vector<double>&A){
  std::vector<double> D(n); double sumD=0; for(int i=0;i<n;++i){D[i]=1.0+(double)(i/3);sumD+=D[i];}
  A.assign((size_t)n*n,0.0);
  for(int j=0;j<n;++j)for(int i=0;i<n;++i)
    A[i+(size_t)j*n]=(((i==j)?D[i]:0.0)-(2.0/n)*(D[i]+D[j])+(4.0/((double)n*n))*sumD)*s;
}
static double orthk(const double*dM,int n,int rnk){ // ||M^T M - I_rnk||, M is n x rnk, lda=n
  double*dG;cudaMalloc(&dG,8*(size_t)rnk*rnk);double one=1,zero=0;
  cublasDgemm(cb,CUBLAS_OP_T,CUBLAS_OP_N,rnk,rnk,n,&one,dM,n,dM,n,&zero,dG,rnk);
  std::vector<double>G((size_t)rnk*rnk);cudaMemcpy(G.data(),dG,8*(size_t)rnk*rnk,cudaMemcpyDeviceToHost);
  double e=0;for(int j=0;j<rnk;++j)for(int i=0;i<rnk;++i){double d=fabs(G[i+(size_t)j*rnk]-(i==j?1.0:0.0));if(d>e)e=d;}
  cudaFree(dG);return e;
}
static void run(int n,int kk){
  double s=ldexp(1.0,kk);std::vector<double>A;buildA(n,s,A);
  int rnk=n/2,pp=n/4; long niters=2;
  double*dA,*dS,*dU,*dV;int*di;
  cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dS,8*(size_t)rnk);cudaMalloc(&dU,8*(size_t)n*rnk);cudaMalloc(&dV,8*(size_t)n*rnk);cudaMalloc(&di,4);
  cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  cusolverDnParams_t p;cusolverDnCreateParams(&p);size_t wd=0,wh=0;
  cusolverDnXgesvdr_bufferSize(sh,p,'S','S',(int64_t)n,(int64_t)n,(int64_t)rnk,(int64_t)pp,niters,
    CUDA_R_64F,dA,n,CUDA_R_64F,dS,CUDA_R_64F,dU,n,CUDA_R_64F,dV,n,CUDA_R_64F,&wd,&wh);
  void*bd;cudaMalloc(&bd,wd?wd:1);std::vector<char>bh(wh?wh:1);
  cusolverStatus_t st=cusolverDnXgesvdr(sh,p,'S','S',(int64_t)n,(int64_t)n,(int64_t)rnk,(int64_t)pp,niters,
    CUDA_R_64F,dA,n,CUDA_R_64F,dS,CUDA_R_64F,dU,n,CUDA_R_64F,dV,n,CUDA_R_64F,bd,wd,bh.data(),wh,di);
  cudaDeviceSynchronize();int info=0;cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
  double ou=orthk(dU,n,rnk),ov=orthk(dV,n,rnk);
  printf("  gesvdr n=%4d rank=%d k=%4d st=%d info=%d orthU=%.3e orthV=%.3e %s\n",n,rnk,kk,(int)st,info,ou,ov,(ou>1e-9||ov>1e-9)?"FLAG":"");
  cudaFree(dA);cudaFree(dS);cudaFree(dU);cudaFree(dV);cudaFree(di);cudaFree(bd);cusolverDnDestroyParams(p);
}
int main(){
  cusolverDnCreate(&sh);cublasCreate(&cb);
  int ver=0;cusolverGetVersion(&ver);printf("cuSOLVER %d  (Xgesvdr randomized SVD, repeated singular values)\n",ver);
  for(int n : {32,64,256}) for(int kk : {0,-490}) run(n,kk);
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
