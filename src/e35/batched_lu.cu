// Different code path: batched LU (cublasDgetrfBatched + cublasDgetrsBatched) vs single cuSOLVER getrf/getrs,
// and batch self-consistency (identical inputs must give identical solutions). A well-conditioned, b random.
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
static std::mt19937_64 rng(11);
static double resid(const std::vector<double>&A,const std::vector<double>&x,const std::vector<double>&b,int n){
  double num=0,den=0; for(int i=0;i<n;++i){ double r=-b[i]; for(int j=0;j<n;++j) r+=A[i+(size_t)j*n]*x[j]; num+=r*r; den+=b[i]*b[i]; } return std::sqrt(num/den);
}
int main(){
  cusolverDnHandle_t sh; cusolverDnCreate(&sh); cublasHandle_t cb; cublasCreate(&cb);
  int n=64; std::uniform_real_distribution<double> U(-1,1);
  std::vector<double> A((size_t)n*n), b(n);
  for(int j=0;j<n;++j)for(int i=0;i<n;++i) A[i+(size_t)j*n]=U(rng)+(i==j?2.0*n:0.0); // diag dominant
  for(int i=0;i<n;++i) b[i]=U(rng);

  double* dA; cudaMalloc(&dA,8*(size_t)n*n); cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  double* dB; cudaMalloc(&dB,8*n); cudaMemcpy(dB,b.data(),8*n,cudaMemcpyHostToDevice);
  int* dip; cudaMalloc(&dip,4*n); int* di; cudaMalloc(&di,4); int lw=0;
  cusolverDnDgetrf_bufferSize(sh,n,n,dA,n,&lw); double* w; cudaMalloc(&w,8*(size_t)lw);
  cusolverDnDgetrf(sh,n,n,dA,n,w,dip,di);
  cusolverDnDgetrs(sh,CUBLAS_OP_N,n,1,dA,n,dip,dB,n,di); cudaDeviceSynchronize();
  std::vector<double> x1(n); cudaMemcpy(x1.data(),dB,8*n,cudaMemcpyDeviceToHost);
  printf("single  getrf/getrs residual = %.3e\n", resid(A,x1,b,n));

  int bs=4;
  std::vector<double*> hAarr(bs), hBarr(bs);
  for(int k=0;k<bs;++k){ cudaMalloc(&hAarr[k],8*(size_t)n*n); cudaMemcpy(hAarr[k],A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
    cudaMalloc(&hBarr[k],8*n); cudaMemcpy(hBarr[k],b.data(),8*n,cudaMemcpyHostToDevice); }
  double **dAarr,**dBarr; cudaMalloc(&dAarr,sizeof(double*)*bs); cudaMalloc(&dBarr,sizeof(double*)*bs);
  cudaMemcpy(dAarr,hAarr.data(),sizeof(double*)*bs,cudaMemcpyHostToDevice);
  cudaMemcpy(dBarr,hBarr.data(),sizeof(double*)*bs,cudaMemcpyHostToDevice);
  int* dpiv; cudaMalloc(&dpiv,4*(size_t)n*bs); int* dinfo; cudaMalloc(&dinfo,4*bs);
  cublasDgetrfBatched(cb,n,dAarr,n,dpiv,dinfo,bs);
  int hinfo=0; cublasDgetrsBatched(cb,CUBLAS_OP_N,n,1,(const double*const*)dAarr,n,dpiv,dBarr,n,&hinfo,bs);
  cudaDeviceSynchronize();
  std::vector<std::vector<double>> X(bs,std::vector<double>(n));
  for(int k=0;k<bs;++k) cudaMemcpy(X[k].data(),hBarr[k],8*n,cudaMemcpyDeviceToHost);
  double maxdev=0; for(int k=1;k<bs;++k) for(int i=0;i<n;++i){ double d=std::fabs(X[k][i]-X[0][i]); if(d>maxdev)maxdev=d; }
  double rb=resid(A,X[0],b,n);
  double sb=0; for(int i=0;i<n;++i){ double d=std::fabs(X[0][i]-x1[i]); if(d>sb)sb=d; }
  printf("batched getrsBatched residual = %.3e  (trsm info=%d)\n", rb, hinfo);
  printf("batch self-consistency (max |elem_k - elem_0|) = %.3e %s\n", maxdev, maxdev>1e-12?"FLAG":"");
  printf("batched vs single (max |x_batched - x_single|) = %.3e %s\n", sb, sb>1e-9?"FLAG":"");
  return 0;
}
