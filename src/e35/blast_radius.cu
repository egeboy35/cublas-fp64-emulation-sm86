// Blast-radius map of the deflation defect (bug 7256576) across cuSOLVER symmetric/Hermitian eigen APIs.
// Trigger: A = Q diag(D) Q^T with repeated D (1+floor(i/3)), scaled by 2^k. Which public routines return
// non-orthonormal eigenvectors (status success, info 0) at small norm? syevj/gesvdj are the clean controls.
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuComplex.h>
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
static double orthZ(const cuDoubleComplex*dM,int n){
  cuDoubleComplex*dG;cudaMalloc(&dG,16*(size_t)n*n);cuDoubleComplex one={1,0},zero={0,0};
  cublasZgemm(cb,CUBLAS_OP_C,CUBLAS_OP_N,n,n,n,&one,dM,n,dM,n,&zero,dG,n);
  std::vector<cuDoubleComplex>G((size_t)n*n);cudaMemcpy(G.data(),dG,16*(size_t)n*n,cudaMemcpyDeviceToHost);
  double e=0;for(int j=0;j<n;++j)for(int i=0;i<n;++i){double re=G[i+(size_t)j*n].x-(i==j?1.0:0.0),im=G[i+(size_t)j*n].y;double d=sqrt(re*re+im*im);if(d>e)e=d;}
  cudaFree(dG);return e;
}
static void sygvd(int n,int k){ // generalized A x = lambda B x, B=I
  double s=ldexp(1.0,k);std::vector<double>A;buildA(n,s,A);std::vector<double>B((size_t)n*n,0.0);for(int i=0;i<n;++i)B[i+(size_t)i*n]=1.0;
  double*dA,*dB,*dW;int*di;cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dB,8*(size_t)n*n);cudaMalloc(&dW,8*n);cudaMalloc(&di,4);
  cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);cudaMemcpy(dB,B.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  int lw=0;cusolverDnDsygvd_bufferSize(sh,CUSOLVER_EIG_TYPE_1,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dB,n,dW,&lw);
  double*w;cudaMalloc(&w,8*(size_t)lw);
  cusolverStatus_t st=cusolverDnDsygvd(sh,CUSOLVER_EIG_TYPE_1,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dB,n,dW,w,lw,di);
  cudaDeviceSynchronize();int info=0;cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);double o=orthR(dA,n);
  printf("  sygvd   n=%4d k=%4d st=%d info=%d orth=%.3e %s\n",n,k,(int)st,info,o,o>1e-9?"FLAG":"");
  cudaFree(dA);cudaFree(dB);cudaFree(dW);cudaFree(di);cudaFree(w);
}
static void syevdx(int n,int k){
  double s=ldexp(1.0,k);std::vector<double>A;buildA(n,s,A);
  double*dA,*dW;int*di;cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dW,8*n);cudaMalloc(&di,4);
  cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  int meig=0,lw=0;double vl=0,vu=0;int il=0,iu=0;
  cusolverDnDsyevdx_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUSOLVER_EIG_RANGE_ALL,CUBLAS_FILL_MODE_LOWER,n,dA,n,vl,vu,il,iu,&meig,dW,&lw);
  double*w;cudaMalloc(&w,8*(size_t)lw);
  cusolverStatus_t st=cusolverDnDsyevdx(sh,CUSOLVER_EIG_MODE_VECTOR,CUSOLVER_EIG_RANGE_ALL,CUBLAS_FILL_MODE_LOWER,n,dA,n,vl,vu,il,iu,&meig,dW,w,lw,di);
  cudaDeviceSynchronize();int info=0;cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);double o=orthR(dA,n);
  printf("  syevdx  n=%4d k=%4d st=%d info=%d orth=%.3e %s\n",n,k,(int)st,info,o,o>1e-9?"FLAG":"");
  cudaFree(dA);cudaFree(dW);cudaFree(di);cudaFree(w);
}
static void zheevd(int n,int k){
  double s=ldexp(1.0,k);std::vector<double>A;buildA(n,s,A);
  std::vector<cuDoubleComplex>Z((size_t)n*n);for(size_t t=0;t<Z.size();++t){Z[t].x=A[t];Z[t].y=0.0;}
  cuDoubleComplex*dA;double*dW;int*di;cudaMalloc(&dA,16*(size_t)n*n);cudaMalloc(&dW,8*n);cudaMalloc(&di,4);
  cudaMemcpy(dA,Z.data(),16*(size_t)n*n,cudaMemcpyHostToDevice);
  int lw=0;cusolverDnZheevd_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,&lw);
  cuDoubleComplex*w;cudaMalloc(&w,16*(size_t)lw);
  cusolverStatus_t st=cusolverDnZheevd(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,w,lw,di);
  cudaDeviceSynchronize();int info=0;cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);double o=orthZ(dA,n);
  printf("  zheevd  n=%4d k=%4d st=%d info=%d orth=%.3e %s\n",n,k,(int)st,info,o,o>1e-9?"FLAG":"");
  cudaFree(dA);cudaFree(dW);cudaFree(di);cudaFree(w);
}
int main(){
  cusolverDnCreate(&sh);cublasCreate(&cb);
  int ver=0;cusolverGetVersion(&ver);printf("cuSOLVER %d  (blast-radius: repeated eigenvalues + small norm)\n",ver);
  for(int n : {8,32}) for(int k : {0,-490}){ sygvd(n,k); syevdx(n,k); zheevd(n,k); }
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
