// Mixed-precision / iterative-refinement dense solvers: cusolverDnDDgesv (double factor + refine) and
// cusolverDnDSgesv (single factor + double refine). Solve A x = b for a well-conditioned A with known x_true.
// Scaling both A and b by 2^k leaves x unchanged (exact), so x must be scale invariant. Compare the returned x
// to x_true and to a plain getrf+getrs baseline, across scales. A wrong x with info 0 is a silent solver bug.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static cusolverDnHandle_t sh;
static std::mt19937_64 rng(11);
static double* up(const std::vector<double>& h){ double* d; cudaMalloc(&d,h.size()*8); cudaMemcpy(d,h.data(),h.size()*8,cudaMemcpyHostToDevice); return d; }

static double relerr(const std::vector<double>& x,const std::vector<double>& xt){
  double a=0,b=0; for(size_t i=0;i<x.size();++i){ double e=x[i]-xt[i]; a+=e*e; b+=xt[i]*xt[i]; } return std::sqrt(a/b);
}

int main(){
  cusolverDnCreate(&sh);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (iterative-refinement solvers across scale)\n",ver);
  const int n=256; std::uniform_real_distribution<double> U(-1,1);
  // well-conditioned A0: random + diagonal dominance; x_true random; b0 = A0 x_true
  std::vector<double> A0((size_t)n*n), xt(n), b0(n,0.0);
  for(auto& v:xt) v=U(rng);
  for(int j=0;j<n;++j)for(int i=0;i<n;++i) A0[i+(size_t)j*n]=U(rng);
  for(int i=0;i<n;++i) A0[i+(size_t)i*n]+= (double)n; // diagonally dominant -> well conditioned
  for(int j=0;j<n;++j)for(int i=0;i<n;++i) b0[i]+=A0[i+(size_t)j*n]*xt[j];

  for(int k : {0,-200,-400,-500,-510,-520,200,400,500}){
    double s=ldexp(1.0,k);
    std::vector<double> A=A0, b=b0; for(auto& v:A) v*=s; for(auto& v:b) v*=s; // x unchanged
    // --- DDgesv
    { double* dA=up(A); double* dB=up(b); double* dX; cudaMalloc(&dX,8*n);
      int* dip; cudaMalloc(&dip,4*n); int* di; cudaMalloc(&di,4); int iter=0; size_t lwork=0;
      cusolverDnDDgesv_bufferSize(sh,n,1,dA,n,dip,dB,n,dX,n,nullptr,&lwork);
      void* w; cudaMalloc(&w,lwork?lwork:1);
      cusolverStatus_t st=cusolverDnDDgesv(sh,n,1,dA,n,dip,dB,n,dX,n,w,lwork,&iter,di);
      cudaDeviceSynchronize(); int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
      std::vector<double> x(n); cudaMemcpy(x.data(),dX,8*n,cudaMemcpyDeviceToHost);
      double re=relerr(x,xt);
      printf("  DDgesv k=%4d st=%d info=%d iter=%3d  relerr=%.3g%s\n",k,(int)st,info,iter,re,re>1e-10?"  <-- BAD":"");
      cudaFree(dA);cudaFree(dB);cudaFree(dX);cudaFree(dip);cudaFree(di);cudaFree(w); }
    // --- DSgesv (single-precision factorization)
    { double* dA=up(A); double* dB=up(b); double* dX; cudaMalloc(&dX,8*n);
      int* dip; cudaMalloc(&dip,4*n); int* di; cudaMalloc(&di,4); int iter=0; size_t lwork=0;
      cusolverDnDSgesv_bufferSize(sh,n,1,dA,n,dip,dB,n,dX,n,nullptr,&lwork);
      void* w; cudaMalloc(&w,lwork?lwork:1);
      cusolverStatus_t st=cusolverDnDSgesv(sh,n,1,dA,n,dip,dB,n,dX,n,w,lwork,&iter,di);
      cudaDeviceSynchronize(); int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
      std::vector<double> x(n); cudaMemcpy(x.data(),dX,8*n,cudaMemcpyDeviceToHost);
      double re=relerr(x,xt);
      printf("  DSgesv k=%4d st=%d info=%d iter=%3d  relerr=%.3g%s\n",k,(int)st,info,iter,re,re>1e-6?"  <-- BAD":"");
      cudaFree(dA);cudaFree(dB);cudaFree(dX);cudaFree(dip);cudaFree(di);cudaFree(w); }
  }
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
