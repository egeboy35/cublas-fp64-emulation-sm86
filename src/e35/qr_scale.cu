// QR (geqrf + orgqr) orthogonality at small norm. A = Q diag(1+floor(i/3)) Q^T scaled by 2^k. Householder
// QR has no deflation, so Q should stay orthonormal at every scale; this checks whether small norm breaks it.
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
static double orthR(const double*dM,int n){
  double*dG;cudaMalloc(&dG,8*(size_t)n*n);double one=1,zero=0;
  cublasDgemm(cb,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,dM,n,dM,n,&zero,dG,n);
  std::vector<double>G((size_t)n*n);cudaMemcpy(G.data(),dG,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double e=0;for(int j=0;j<n;++j)for(int i=0;i<n;++i){double d=fabs(G[i+(size_t)j*n]-(i==j?1.0:0.0));if(d>e)e=d;}
  cudaFree(dG);return e;
}
static void qr(int n,int k){
  double s=ldexp(1.0,k);std::vector<double>A;buildA(n,s,A);
  double*dA,*dT;int*di;cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dT,8*n);cudaMalloc(&di,4);
  cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  int lw=0;cusolverDnDgeqrf_bufferSize(sh,n,n,dA,n,&lw);
  double*w;cudaMalloc(&w,8*(size_t)lw);
  cusolverStatus_t s1=cusolverDnDgeqrf(sh,n,n,dA,n,dT,w,lw,di);cudaDeviceSynchronize();
  int lw2=0;cusolverDnDorgqr_bufferSize(sh,n,n,n,dA,n,dT,&lw2);
  double*w2;cudaMalloc(&w2,8*(size_t)lw2);
  cusolverStatus_t s2=cusolverDnDorgqr(sh,n,n,n,dA,n,dT,w2,lw2,di);cudaDeviceSynchronize();
  int info=0;cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);double o=orthR(dA,n);
  printf("  qr n=%4d k=%4d geqrf=%d orgqr=%d info=%d ||Q^T Q - I||=%.3e %s\n",n,k,(int)s1,(int)s2,info,o,o>1e-9?"FLAG":"");
  cudaFree(dA);cudaFree(dT);cudaFree(di);cudaFree(w);cudaFree(w2);
}
int main(){
  cusolverDnCreate(&sh);cublasCreate(&cb);
  int ver=0;cusolverGetVersion(&ver);printf("cuSOLVER %d  (QR orthogonality at small norm)\n",ver);
  for(int n : {8,32,256}) for(int k : {0,-490,-520}) qr(n,k);
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
