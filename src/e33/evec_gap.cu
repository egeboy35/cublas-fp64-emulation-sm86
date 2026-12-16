// Near-degenerate eigenvalues at NORMAL scale (norm ~1): does syevd lose eigenvector orthogonality when the
// gaps between eigenvalues are tiny? Spectrum: pairs {base, base + gap} for base = 1,2,3,... and shrinking gap.
// Eigenvectors are well defined as long as gap > 0; LAPACK keeps them orthonormal via relative deflation.
// Compare syevd (D&C) with syevj (Jacobi) on the identical matrix.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <vector>

static cusolverDnHandle_t sh; static cublasHandle_t bh;
static double* up(const std::vector<double>& h){ double* d; cudaMalloc(&d,h.size()*8); cudaMemcpy(d,h.data(),h.size()*8,cudaMemcpyHostToDevice); return d; }
static double orth(int n,const std::vector<double>& V){
  double* dV=up(V); double* dP; cudaMalloc(&dP,8*(size_t)n*n); double one=1,zero=0;
  cublasDgemm(bh,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,dV,n,dV,n,&zero,dP,n);
  std::vector<double> P(n*n); cudaMemcpy(P.data(),dP,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double s=0; for(int i=0;i<n;++i)for(int j=0;j<n;++j){double e=P[i+(size_t)j*n]-(i==j); s+=e*e;}
  cudaFree(dV); cudaFree(dP); return std::sqrt(s);
}
// A = Q diag(d) Q^T, Q = I - (2/n) ones ones^T
static std::vector<double> build(int n,const std::vector<double>& d){
  std::vector<double> A((size_t)n*n); double c=2.0/n;
  for(int i=0;i<n;++i)for(int j=0;j<n;++j){ double acc=0;
    for(int p=0;p<n;++p){ double qip=(i==p?1.0:0.0)-c, qpj=(p==j?1.0:0.0)-c; acc+=qip*d[p]*qpj; }
    A[i+(size_t)j*n]=acc; }
  return A;
}
static double run(int n,const std::vector<double>& A,bool jac,int& info){
  double* dA=up(A); double* dW; cudaMalloc(&dW,8*n); int* di; cudaMalloc(&di,4); int lw=0;
  double* w;
  if(!jac){ cusolverDnDsyevd_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,&lw);
    cudaMalloc(&w,8*(size_t)lw); cusolverDnDsyevd(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,w,lw,di); }
  else { syevjInfo_t p; cusolverDnCreateSyevjInfo(&p);
    cusolverDnDsyevj_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,&lw,p);
    cudaMalloc(&w,8*(size_t)lw); cusolverDnDsyevj(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,w,lw,di,p); }
  cudaDeviceSynchronize(); cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
  std::vector<double> V(n*n); cudaMemcpy(V.data(),dA,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double o=orth(n,V); cudaFree(dA); cudaFree(dW); cudaFree(di); cudaFree(w); return o;
}
int main(){
  cusolverDnCreate(&sh); cublasCreate(&bh);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (near-degenerate eigenvalues at norm ~1)\n",ver);
  const int n=32;
  printf("  %-8s  %12s  %12s\n","gap","syevd","syevj");
  for(double gap : {1.0,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12,1e-13,1e-14,1e-15,1e-16,0.0}){
    std::vector<double> d(n);
    for(int i=0;i<n;++i) d[i]=(1.0+i/2)+((i&1)?gap:0.0); // pairs: {1,1+gap, 2,2+gap, ...}
    auto A=build(n,d); int i1,i2;
    double od=run(n,A,false,i1), oj=run(n,A,true,i2);
    printf("  %-8.0e  %12.3g  %12.3g   (info %d/%d)%s\n",gap,od,oj,i1,i2,(od>1e-10&&oj<1e-10)?"  syevd BAD":"");
  }
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
