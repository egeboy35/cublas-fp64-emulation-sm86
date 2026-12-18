// Self-contained reproducer: cusolverDnXgesvdp (polar-decomposition SVD) returns non-orthonormal left
// and right singular vectors with status = CUSOLVER_STATUS_SUCCESS and info = 0 -- a SILENT wrong result
// -- for an 8x8 symmetric matrix that has REPEATED singular values and a small norm (scaled by 2^-490).
// The same matrix at scale 1 is correct, and cusolverDnDgesvdj on the small matrix is correct.
// This is the same root cause as bug 7256576 (the symmetric divide-and-conquer eigenstep that gesvdp
// runs on its SPD polar factor), surfacing through a different, widely-used public API (the SVD).
// Build: nvcc -arch=sm_86 repro_gesvdp8.cu -lcusolver -lcublas
// Seen identical on CUDA 13.3 (cuSOLVER 12206) and 13.5.1 (12402), RTX 3070 Laptop (sm_86), WSL2.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <stdio.h>
#include <vector>

static cublasHandle_t bh;
static double orth(const double* dM,int n){
  double* dG; cudaMalloc(&dG,8*(size_t)n*n); double one=1,zero=0;
  cublasDgemm(bh,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,dM,n,dM,n,&zero,dG,n);
  std::vector<double> G((size_t)n*n); cudaMemcpy(G.data(),dG,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double e=0; for(int j=0;j<n;++j)for(int i=0;i<n;++i){double d=fabs(G[i+(size_t)j*n]-(i==j?1.0:0.0));if(d>e)e=d;}
  cudaFree(dG); return e;
}
int main(){
  const int n=8;
  double D[8]; for(int i=0;i<n;++i) D[i]=1.0+(double)(i/3); // {1,1,1,2,2,2,3,3}: repeated singular values
  const double c=2.0/n; std::vector<double> A0((size_t)n*n);
  for(int i=0;i<n;++i)for(int j=0;j<n;++j){ double a=0; for(int p=0;p<n;++p){double qip=(i==p?1.0:0.0)-c,qpj=(p==j?1.0:0.0)-c; a+=qip*D[p]*qpj;} A0[i+(size_t)j*n]=a; }
  cusolverDnHandle_t sh; cusolverDnCreate(&sh); cublasCreate(&bh);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (Xgesvdp, repeated singular values, 8x8)\n",ver);
  auto run=[&](int k){
    std::vector<double> A=A0; double s=ldexp(1.0,k); for(auto& x:A)x*=s;
    double *dA,*dS,*dU,*dV; int* di;
    cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dS,8*n);cudaMalloc(&dU,8*(size_t)n*n);cudaMalloc(&dV,8*(size_t)n*n);cudaMalloc(&di,4);
    cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
    cusolverDnParams_t p; cusolverDnCreateParams(&p); size_t wd=0,wh=0; double herr=0;
    cusolverDnXgesvdp_bufferSize(sh,p,CUSOLVER_EIG_MODE_VECTOR,1,(int64_t)n,(int64_t)n,CUDA_R_64F,dA,n,CUDA_R_64F,dS,CUDA_R_64F,dU,n,CUDA_R_64F,dV,n,CUDA_R_64F,&wd,&wh);
    void* bd; cudaMalloc(&bd,wd?wd:1); std::vector<char> bhost(wh?wh:1);
    cusolverStatus_t st=cusolverDnXgesvdp(sh,p,CUSOLVER_EIG_MODE_VECTOR,1,(int64_t)n,(int64_t)n,CUDA_R_64F,dA,n,CUDA_R_64F,dS,CUDA_R_64F,dU,n,CUDA_R_64F,dV,n,CUDA_R_64F,bd,wd,bhost.data(),wh,di,&herr);
    cudaDeviceSynchronize(); int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
    printf("Xgesvdp k=%4d : status=%d info=%d  ||U^T U - I||=%.3g  ||V^T V - I||=%.3g\n",k,(int)st,info,orth(dU,n),orth(dV,n));
    cudaFree(dA);cudaFree(dS);cudaFree(dU);cudaFree(dV);cudaFree(di);cudaFree(bd);cusolverDnDestroyParams(p);
  };
  run(0); run(-490);
  { // gesvdj control at 2^-490
    std::vector<double> A=A0; double s=ldexp(1.0,-490); for(auto& x:A)x*=s;
    double *dA,*dS,*dU,*dV; int* di;
    cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dS,8*n);cudaMalloc(&dU,8*(size_t)n*n);cudaMalloc(&dV,8*(size_t)n*n);cudaMalloc(&di,4);
    cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
    gesvdjInfo_t pj; cusolverDnCreateGesvdjInfo(&pj); int lw=0;
    cusolverDnDgesvdj_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,1,n,n,dA,n,dS,dU,n,dV,n,&lw,pj);
    double* wk; cudaMalloc(&wk,8*(size_t)lw);
    cusolverStatus_t st=cusolverDnDgesvdj(sh,CUSOLVER_EIG_MODE_VECTOR,1,n,n,dA,n,dS,dU,n,dV,n,wk,lw,di,pj);
    cudaDeviceSynchronize(); int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
    printf("Dgesvdj k=-490 : status=%d info=%d  ||U^T U - I||=%.3g  ||V^T V - I||=%.3g\n",(int)st,info,orth(dU,n),orth(dV,n));
  }
  return 0;
}
