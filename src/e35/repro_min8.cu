// Self-contained minimal reproducer for bug 7256576.
// cusolverDnDsyevd returns eigenvectors that are NOT orthonormal (||V^T V - I|| ~ 3.7e-1) with
// status = CUSOLVER_STATUS_SUCCESS and info = 0 -- a SILENT wrong result -- for an 8x8 symmetric
// matrix that has repeated eigenvalues and a small norm (scaled by 2^-490). The identical matrix at
// scale 1 is correct, and cusolverDnDsyevj on the small matrix is correct. Eigenvectors are scale
// invariant and scaling by a power of two is exact, so the small-norm result must match scale 1; it
// does not. Trigger needs BOTH repeated eigenvalues and norm below ~2^-485 (see repo for the sweep).
// Build: nvcc -arch=sm_86 repro_min8.cu -lcusolver -lcublas
// Seen identical on CUDA 13.3 (cuSOLVER 12206) and 13.5.1 (12402), RTX 3070 Laptop (sm_86), WSL2.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <stdio.h>
#include <vector>

static double orth(cublasHandle_t bh,int n,const std::vector<double>& V){
  double *dV,*dP; cudaMalloc(&dV,8*(size_t)n*n); cudaMalloc(&dP,8*(size_t)n*n);
  cudaMemcpy(dV,V.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  const double one=1,zero=0;
  cublasDgemm(bh,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,dV,n,dV,n,&zero,dP,n);
  std::vector<double> P((size_t)n*n); cudaMemcpy(P.data(),dP,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double s=0; for(int i=0;i<n;++i)for(int j=0;j<n;++j){double e=P[i+(size_t)j*n]-(i==j);s+=e*e;}
  cudaFree(dV);cudaFree(dP); return std::sqrt(s);
}

int main(){
  const int n=8;
  // A0 = Q diag(D) Q^T,  Q = I - (2/n) ones ones^T (orthogonal),  D = 1 + floor(i/3) = {1,1,1,2,2,2,3,3}
  double D[8]; for(int i=0;i<n;++i) D[i]=1.0+(double)(i/3);
  const double c=2.0/n;
  std::vector<double> A0((size_t)n*n);
  for(int i=0;i<n;++i)for(int j=0;j<n;++j){
    double acc=0; for(int p=0;p<n;++p){ double qip=(i==p?1.0:0.0)-c, qpj=(p==j?1.0:0.0)-c; acc+=qip*D[p]*qpj; }
    A0[i+(size_t)j*n]=acc;
  }
  printf("8x8 symmetric A0 (eigenvalues {1,1,1,2,2,2,3,3}); the tested matrix is A0 * 2^-490:\n");
  for(int i=0;i<n;++i){ for(int j=0;j<n;++j) printf("% .6f ",A0[i+(size_t)j*n]); printf("\n"); }

  cusolverDnHandle_t sh; cusolverDnCreate(&sh);
  cublasHandle_t bh; cublasCreate(&bh);
  int ver=0; cusolverGetVersion(&ver); printf("\ncuSOLVER %d\n",ver);

  for(int k : {0,-490}){
    std::vector<double> A=A0; double s=ldexp(1.0,k); for(auto& x:A)x*=s;
    double* dA; cudaMalloc(&dA,8*(size_t)n*n); cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
    double* dW; cudaMalloc(&dW,8*n); int* di; cudaMalloc(&di,4); int lw=0;
    cusolverDnDsyevd_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,&lw);
    double* w; cudaMalloc(&w,8*(size_t)lw);
    cusolverStatus_t st=cusolverDnDsyevd(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,w,lw,di);
    cudaDeviceSynchronize(); int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
    std::vector<double> V((size_t)n*n); cudaMemcpy(V.data(),dA,8*(size_t)n*n,cudaMemcpyDeviceToHost);
    printf("k=%4d  syevd : status=%d info=%d  ||V^T V - I|| = %.3g\n",k,(int)st,info,orth(bh,n,V));
    cudaFree(dA);cudaFree(dW);cudaFree(di);cudaFree(w);
  }
  { // syevj control on the small matrix
    std::vector<double> A=A0; double s=ldexp(1.0,-490); for(auto& x:A)x*=s;
    double* dA; cudaMalloc(&dA,8*(size_t)n*n); cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
    double* dW; cudaMalloc(&dW,8*n); int* di; cudaMalloc(&di,4); int lw=0;
    syevjInfo_t par; cusolverDnCreateSyevjInfo(&par);
    cusolverDnDsyevj_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,&lw,par);
    double* w; cudaMalloc(&w,8*(size_t)lw);
    cusolverStatus_t st=cusolverDnDsyevj(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,w,lw,di,par);
    cudaDeviceSynchronize(); int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
    std::vector<double> V((size_t)n*n); cudaMemcpy(V.data(),dA,8*(size_t)n*n,cudaMemcpyDeviceToHost);
    printf("k=-490  syevj : status=%d info=%d  ||V^T V - I|| = %.3g\n",(int)st,info,orth(bh,n,V));
  }
  return 0;
}
