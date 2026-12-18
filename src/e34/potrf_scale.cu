// cusolverDnXpotrf (Cholesky): does the positive-definiteness check scale with the matrix norm?
// Well-conditioned SPD A = Q diag(1+i/3) Q^T (eigenvalues 1..~342, all > 0) scaled by 2^k. Scaling by a
// power of two is exact, so A stays exactly SPD at every scale. A correct potrf must return info=0 and a
// factor with ||L L^T - A||/||A|| ~ eps at ALL scales. If an absolute pivot tolerance is used, tiny-norm
// A could be falsely rejected (info>0) or mis-factored -- same absolute-vs-relative root cause as the
// eigenvector bug. Lower uplo.
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

int main(){
  cusolverDnHandle_t sh; cusolverDnCreate(&sh);
  cublasHandle_t cb; cublasCreate(&cb);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (Xpotrf small-norm definiteness)\n",ver);
  int n=512;
  std::vector<double> D(n); double sumD=0; for(int i=0;i<n;++i){ D[i]=1.0+i/3.0; sumD+=D[i]; }
  std::vector<double> A0((size_t)n*n);
  for(int j=0;j<n;++j) for(int i=0;i<n;++i)
    A0[i+(size_t)j*n] = ((i==j)?D[i]:0.0) - (2.0/n)*(D[i]+D[j]) + (4.0/((double)n*n))*sumD;
  for(int k : {0,-200,-460,-500,-520,-540}){
    double s=ldexp(1.0,k);
    std::vector<double> A((size_t)n*n); for(size_t t=0;t<A.size();++t) A[t]=A0[t]*s;
    double *dA,*dL,*dR; int* di;
    cudaMalloc(&dA,sizeof(double)*(size_t)n*n); cudaMalloc(&dL,sizeof(double)*(size_t)n*n);
    cudaMalloc(&dR,sizeof(double)*(size_t)n*n); cudaMalloc(&di,sizeof(int));
    cudaMemcpy(dA,A.data(),sizeof(double)*(size_t)n*n,cudaMemcpyHostToDevice);
    cusolverDnParams_t p; cusolverDnCreateParams(&p);
    size_t wd=0,wh=0;
    cusolverDnXpotrf_bufferSize(sh,p,CUBLAS_FILL_MODE_LOWER,(int64_t)n,CUDA_R_64F,dA,n,CUDA_R_64F,&wd,&wh);
    void* bd; cudaMalloc(&bd,wd?wd:1); std::vector<char> bh(wh?wh:1);
    cusolverStatus_t st=cusolverDnXpotrf(sh,p,CUBLAS_FILL_MODE_LOWER,(int64_t)n,CUDA_R_64F,dA,n,CUDA_R_64F,
      bd,wd,bh.data(),wh,di);
    cudaDeviceSynchronize();
    int info=0; cudaMemcpy(&info,di,sizeof(int),cudaMemcpyDeviceToHost);
    // dA now holds L in the lower triangle; build full L (zero upper) then R = L L^T
    std::vector<double> L((size_t)n*n); cudaMemcpy(L.data(),dA,sizeof(double)*(size_t)n*n,cudaMemcpyDeviceToHost);
    for(int j=0;j<n;++j) for(int i=0;i<n;++i) if(i<j) L[i+(size_t)j*n]=0.0; // keep lower
    cudaMemcpy(dL,L.data(),sizeof(double)*(size_t)n*n,cudaMemcpyHostToDevice);
    double one=1.0,zero=0.0;
    cublasDgemm(cb,CUBLAS_OP_N,CUBLAS_OP_T,n,n,n,&one,dL,n,dL,n,&zero,dR,n); // R = L L^T
    std::vector<double> R((size_t)n*n); cudaMemcpy(R.data(),dR,sizeof(double)*(size_t)n*n,cudaMemcpyDeviceToHost);
    double num=0,den=0; for(size_t t=0;t<A.size();++t){ double d=R[t]-A[t]; num+=d*d; den+=A[t]*A[t]; }
    double rel=std::sqrt(num/den);
    const char* bad=(st||info!=0||rel>1e-12)?"  <-- FLAG":"";
    printf("n=%d k=%4d st=%d info=%d  ||LL^T-A||/||A||=%.3e%s\n",n,k,(int)st,info,rel,bad);
    cudaFree(dA);cudaFree(dL);cudaFree(dR);cudaFree(di);cudaFree(bd);cusolverDnDestroyParams(p);
  }
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
