// cusolverDnXgesvdp (polar-decomposition SVD): does it keep U/V orthonormal and singular values
// correct at tiny matrix norm? Scale-invariance test on the flagship SPD matrix A = Q diag(1+i/3) Q^T,
// Q = I - (2/n) ones*ones^T (orthogonal). Scaling by 2^k is exact, so correct output at scale 0 and at
// scale 2^k must agree (vectors identical, singular values *2^k). gesvd(QR)/gesvdj(Jacobi) were clean here;
// if gesvdp breaks at small norm it inherits the divide-and-conquer deflation bug via its SPD eigenstep.
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static double orth_err(cublasHandle_t cb, const double* dM, int n, double* dG, std::vector<double>& G){
  double one=1.0, zero=0.0;
  // G = M^T M  (M is n x n column-major)
  cublasDgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, dM, n, dM, n, &zero, dG, n);
  cudaMemcpy(G.data(), dG, sizeof(double)*(size_t)n*n, cudaMemcpyDeviceToHost);
  double e=0;
  for(int j=0;j<n;++j) for(int i=0;i<n;++i){ double d=G[i+(size_t)j*n]-(i==j?1.0:0.0); d=std::fabs(d); if(d>e)e=d; }
  return e;
}

int main(){
  cusolverDnHandle_t sh; cusolverDnCreate(&sh);
  cublasHandle_t cb; cublasCreate(&cb);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (Xgesvdp polar-SVD scale-invariance)\n",ver);
  for(int n : {512,1024}){
    std::vector<double> D(n); double sumD=0; for(int i=0;i<n;++i){ D[i]=1.0+i/3.0; sumD+=D[i]; }
    std::vector<double> A0((size_t)n*n);
    for(int j=0;j<n;++j) for(int i=0;i<n;++i)
      A0[i+(size_t)j*n] = ((i==j)?D[i]:0.0) - (2.0/n)*(D[i]+D[j]) + (4.0/((double)n*n))*sumD;
    // expected singular values at scale 1 = sorted-desc eigenvalues = sorted-desc D
    std::vector<double> expd(D); std::sort(expd.begin(),expd.end(),std::greater<double>());
    for(int k : {0,-200,-460,-490,-500,-520}){
      double s=ldexp(1.0,k);
      std::vector<double> A((size_t)n*n); for(size_t t=0;t<A.size();++t) A[t]=A0[t]*s;
      double *dA,*dS,*dU,*dV,*dG; int* di;
      cudaMalloc(&dA,sizeof(double)*(size_t)n*n); cudaMalloc(&dS,sizeof(double)*n);
      cudaMalloc(&dU,sizeof(double)*(size_t)n*n); cudaMalloc(&dV,sizeof(double)*(size_t)n*n);
      cudaMalloc(&dG,sizeof(double)*(size_t)n*n); cudaMalloc(&di,sizeof(int));
      cudaMemcpy(dA,A.data(),sizeof(double)*(size_t)n*n,cudaMemcpyHostToDevice);
      cusolverDnParams_t p; cusolverDnCreateParams(&p);
      size_t wd=0,wh=0;
      cusolverDnXgesvdp_bufferSize(sh,p,CUSOLVER_EIG_MODE_VECTOR,1,(int64_t)n,(int64_t)n,
        CUDA_R_64F,dA,n, CUDA_R_64F,dS, CUDA_R_64F,dU,n, CUDA_R_64F,dV,n, CUDA_R_64F,&wd,&wh);
      void* bd; cudaMalloc(&bd, wd?wd:1); std::vector<char> bh(wh?wh:1);
      double h_err=0;
      cusolverStatus_t st=cusolverDnXgesvdp(sh,p,CUSOLVER_EIG_MODE_VECTOR,1,(int64_t)n,(int64_t)n,
        CUDA_R_64F,dA,n, CUDA_R_64F,dS, CUDA_R_64F,dU,n, CUDA_R_64F,dV,n, CUDA_R_64F,
        bd,wd, bh.data(),wh, di, &h_err);
      cudaDeviceSynchronize();
      int info=0; cudaMemcpy(&info,di,sizeof(int),cudaMemcpyDeviceToHost);
      std::vector<double> G; G.resize((size_t)n*n);
      double ou=orth_err(cb,dU,n,dG,G), ov=orth_err(cb,dV,n,dG,G);
      std::vector<double> S(n); cudaMemcpy(S.data(),dS,sizeof(double)*n,cudaMemcpyDeviceToHost);
      double sverr=0; for(int i=0;i<n;++i){ double e=std::fabs(S[i]-s*expd[i])/(s*expd[i]); if(e>sverr)sverr=e; }
      const char* bad = (st||info||ou>1e-9||ov>1e-9||sverr>1e-6) ? "  <-- FLAG" : "";
      printf("n=%4d k=%4d st=%d info=%d orthU=%.3e orthV=%.3e sv_relerr=%.3e errsig=%.2e%s\n",
             n,k,(int)st,info,ou,ov,sverr,h_err,bad);
      cudaFree(dA);cudaFree(dS);cudaFree(dU);cudaFree(dV);cudaFree(dG);cudaFree(di);cudaFree(bd);
      cusolverDnDestroyParams(p);
    }
  }
  printf("cuda: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
