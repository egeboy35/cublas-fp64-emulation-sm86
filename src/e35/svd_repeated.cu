// High-value retest: the flagship bug class (repeated eigenvalues + small norm) applied to the SVD.
// Part 16 tested gesvdp/potrf with DISTINCT eigenvalues (i/3.0), which is NOT the trigger. Here the
// matrix has EXACTLY repeated singular values (D[i]=1+floor(i/3)) at small norm. gesvdp does polar
// decomposition then an eigenstep on the SPD factor; if that eigenstep is divide-and-conquer it should
// inherit the bug. gesvdj (Jacobi) is the control. A = Q diag(D) Q^T (symmetric SPD, sv = eigenvalues).
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <algorithm>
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
static double orth(const double*dM,int n,double*dG,std::vector<double>&G){
  double one=1,zero=0; cublasDgemm(cb,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,dM,n,dM,n,&zero,dG,n);
  cudaMemcpy(G.data(),dG,sizeof(double)*(size_t)n*n,cudaMemcpyDeviceToHost);
  double e=0;for(int j=0;j<n;++j)for(int i=0;i<n;++i){double d=fabs(G[i+(size_t)j*n]-(i==j?1.0:0.0));if(d>e)e=d;}return e;
}
static void run_gesvdj(int n,int k){
  double s=ldexp(1.0,k); std::vector<double>A;buildA(n,s,A);
  double*dA,*dS,*dU,*dV,*dG;int*di;
  cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dS,8*n);cudaMalloc(&dU,8*(size_t)n*n);cudaMalloc(&dV,8*(size_t)n*n);cudaMalloc(&dG,8*(size_t)n*n);cudaMalloc(&di,4);
  cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  gesvdjInfo_t pj;cusolverDnCreateGesvdjInfo(&pj);
  int lw=0;cusolverDnDgesvdj_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,1,n,n,dA,n,dS,dU,n,dV,n,&lw,pj);
  double*wk;cudaMalloc(&wk,8*(size_t)lw);
  cusolverStatus_t st=cusolverDnDgesvdj(sh,CUSOLVER_EIG_MODE_VECTOR,1,n,n,dA,n,dS,dU,n,dV,n,wk,lw,di,pj);
  cudaDeviceSynchronize();int info=0;cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
  std::vector<double>G;G.resize((size_t)n*n);double ou=orth(dU,n,dG,G),ov=orth(dV,n,dG,G);
  printf("  gesvdj n=%4d k=%4d st=%d info=%d orthU=%.3e orthV=%.3e %s\n",n,k,(int)st,info,ou,ov,(ou>1e-9||ov>1e-9)?"FLAG":"");
  cudaFree(dA);cudaFree(dS);cudaFree(dU);cudaFree(dV);cudaFree(dG);cudaFree(di);cudaFree(wk);cusolverDnDestroyGesvdjInfo(pj);
}
static void run_gesvdp(int n,int k){
  double s=ldexp(1.0,k); std::vector<double>A;buildA(n,s,A);
  double*dA,*dS,*dU,*dV,*dG;int*di;
  cudaMalloc(&dA,8*(size_t)n*n);cudaMalloc(&dS,8*n);cudaMalloc(&dU,8*(size_t)n*n);cudaMalloc(&dV,8*(size_t)n*n);cudaMalloc(&dG,8*(size_t)n*n);cudaMalloc(&di,4);
  cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  cusolverDnParams_t p;cusolverDnCreateParams(&p);size_t wd=0,wh=0;double herr=0;
  cusolverDnXgesvdp_bufferSize(sh,p,CUSOLVER_EIG_MODE_VECTOR,1,(int64_t)n,(int64_t)n,CUDA_R_64F,dA,n,CUDA_R_64F,dS,CUDA_R_64F,dU,n,CUDA_R_64F,dV,n,CUDA_R_64F,&wd,&wh);
  void*bd;cudaMalloc(&bd,wd?wd:1);std::vector<char>bh(wh?wh:1);
  cusolverStatus_t st=cusolverDnXgesvdp(sh,p,CUSOLVER_EIG_MODE_VECTOR,1,(int64_t)n,(int64_t)n,CUDA_R_64F,dA,n,CUDA_R_64F,dS,CUDA_R_64F,dU,n,CUDA_R_64F,dV,n,CUDA_R_64F,bd,wd,bh.data(),wh,di,&herr);
  cudaDeviceSynchronize();int info=0;cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
  std::vector<double>G;G.resize((size_t)n*n);double ou=orth(dU,n,dG,G),ov=orth(dV,n,dG,G);
  printf("  gesvdp n=%4d k=%4d st=%d info=%d orthU=%.3e orthV=%.3e %s\n",n,k,(int)st,info,ou,ov,(ou>1e-9||ov>1e-9)?"FLAG":"");
  cudaFree(dA);cudaFree(dS);cudaFree(dU);cudaFree(dV);cudaFree(dG);cudaFree(di);cudaFree(bd);cusolverDnDestroyParams(p);
}
int main(){
  cusolverDnCreate(&sh); cublasCreate(&cb);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (SVD with REPEATED singular values at small norm)\n",ver);
  for(int n : {8,32,256}) for(int k : {0,-490,-520}){ run_gesvdj(n,k); run_gesvdp(n,k); }
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
