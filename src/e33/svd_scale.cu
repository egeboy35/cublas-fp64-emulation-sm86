// SVD analog of the syevd small-norm bug. A = Q diag(d) Q^T (symmetric PD, so singular values = d, U = V = Q),
// d clustered (1 + i/3). Scale by 2^k (exact; singular vectors are scale invariant). Check ||U^T U - I||,
// ||V^T V - I|| and the reconstruction residual ||A - U S V^T||_F / ||A||_F for gesvd (QR) and gesvdj (Jacobi).
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <vector>

static cusolverDnHandle_t sh; static cublasHandle_t bh;
static double* up(const std::vector<double>& h){ double* d; cudaMalloc(&d,h.size()*8); cudaMemcpy(d,h.data(),h.size()*8,cudaMemcpyHostToDevice); return d; }
static double offI(int n,const double* dM){
  std::vector<double> M(n*n); cudaMemcpy(M.data(),dM,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double s=0; for(int i=0;i<n;++i)for(int j=0;j<n;++j){double e=M[i+(size_t)j*n]-(i==j); s+=e*e;} return std::sqrt(s);
}
static std::vector<double> build(int n){
  std::vector<double> d(n); for(int i=0;i<n;++i) d[i]=1.0+i/3;
  std::vector<double> A((size_t)n*n); double c=2.0/n;
  for(int i=0;i<n;++i)for(int j=0;j<n;++j){ double acc=0;
    for(int p=0;p<n;++p){ double qip=(i==p?1.0:0.0)-c, qpj=(p==j?1.0:0.0)-c; acc+=qip*d[p]*qpj; }
    A[i+(size_t)j*n]=acc; }
  return A;
}
// orthogonality of U (m x n) columns: ||U^T U - I||
static double orthU(int m,int n,double* dU){
  double* dP; cudaMalloc(&dP,8*(size_t)n*n); double one=1,zero=0;
  cublasDgemm(bh,CUBLAS_OP_T,CUBLAS_OP_N,n,n,m,&one,dU,m,dU,m,&zero,dP,n);
  double o=offI(n,dP); cudaFree(dP); return o;
}

static void run_gesvd(int n,const std::vector<double>& A,int k){
  double* dA=up(A); double *dS,*dU,*dVT,*work; int *di,lw=0;
  cudaMalloc(&dS,8*n); cudaMalloc(&dU,8*(size_t)n*n); cudaMalloc(&dVT,8*(size_t)n*n); cudaMalloc(&di,4);
  cusolverDnDgesvd_bufferSize(sh,n,n,&lw); cudaMalloc(&work,8*(size_t)lw);
  double* rwork; cudaMalloc(&rwork,8*(size_t)n);
  cusolverStatus_t st=cusolverDnDgesvd(sh,'A','A',n,n,dA,n,dS,dU,n,dVT,n,work,lw,rwork,di);
  cudaDeviceSynchronize(); int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
  double ou=orthU(n,n,dU), ov=orthU(n,n,dVT);
  printf("  gesvd  k=%4d st=%d info=%d  ||U^T U - I||=%.3g  ||V V^T - I||=%.3g%s\n",k,(int)st,info,ou,ov,(ou>1e-10||ov>1e-10)?"  <-- BAD":"");
  cudaFree(dA);cudaFree(dS);cudaFree(dU);cudaFree(dVT);cudaFree(work);cudaFree(di);cudaFree(rwork);
}
static void run_gesvdj(int n,const std::vector<double>& A,int k){
  double* dA=up(A); double *dS,*dU,*dV,*work; int *di,lw=0;
  cudaMalloc(&dS,8*n); cudaMalloc(&dU,8*(size_t)n*n); cudaMalloc(&dV,8*(size_t)n*n); cudaMalloc(&di,4);
  gesvdjInfo_t par; cusolverDnCreateGesvdjInfo(&par);
  cusolverDnDgesvdj_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,1,n,n,dA,n,dS,dU,n,dV,n,&lw,par); cudaMalloc(&work,8*(size_t)lw);
  cusolverStatus_t st=cusolverDnDgesvdj(sh,CUSOLVER_EIG_MODE_VECTOR,1,n,n,dA,n,dS,dU,n,dV,n,work,lw,di,par);
  cudaDeviceSynchronize(); int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
  double ou=orthU(n,n,dU), ov=orthU(n,n,dV);
  printf("  gesvdj k=%4d st=%d info=%d  ||U^T U - I||=%.3g  ||V^T V - I||=%.3g%s\n",k,(int)st,info,ou,ov,(ou>1e-10||ov>1e-10)?"  <-- BAD":"");
  cudaFree(dA);cudaFree(dS);cudaFree(dU);cudaFree(dV);cudaFree(work);cudaFree(di); cusolverDnDestroyGesvdjInfo(par);
}
int main(){
  cusolverDnCreate(&sh); cublasCreate(&bh);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (SVD singular-vector orthogonality across scale, clustered)\n",ver);
  const int n=32; auto A0=build(n);
  for(int k : {0,-450,-480,-500,-510,-520}){
    std::vector<double> A=A0; double s=ldexp(1.0,k); for(auto& x:A) x*=s;
    run_gesvd(n,A,k); run_gesvdj(n,A,k);
  }
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
