// Characterization of bug 7256576: cusolverDnDsyevd returns non-orthonormal eigenvectors (status 0, info 0)
// for a symmetric matrix with REPEATED eigenvalues at small norm. A = Q diag(D) Q^T,
// Q = I - (2/n) ones*ones^T (orthogonal), scaled by 2^k (exact). syevj (Jacobi) is the clean control.
// spec 0 repeated: D[i]=1+floor(i/3) (clusters of 3 identical) -- the trigger.
// spec 1 distinct: D[i]=1+i/3.0 (all different) -- control, expected clean.
// spec 2 equal:    D[i]=1 (A = scaled identity) -- trivial.
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

static cusolverDnHandle_t sh; static cublasHandle_t cb;

static void buildA(int n,int spec,double s,std::vector<double>& A){
  std::vector<double> D(n); double sumD=0;
  for(int i=0;i<n;++i){ D[i] = spec==0 ? 1.0+(double)(i/3) : spec==1 ? 1.0+i/3.0 : 1.0; sumD+=D[i]; }
  A.assign((size_t)n*n,0.0);
  for(int j=0;j<n;++j) for(int i=0;i<n;++i)
    A[i+(size_t)j*n]=(((i==j)?D[i]:0.0)-(2.0/n)*(D[i]+D[j])+(4.0/((double)n*n))*sumD)*s;
}
static double orth(const double* dV,int n,double* dG,std::vector<double>& G){
  double one=1,zero=0; cublasDgemm(cb,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,dV,n,dV,n,&zero,dG,n);
  cudaMemcpy(G.data(),dG,sizeof(double)*(size_t)n*n,cudaMemcpyDeviceToHost);
  double e=0; for(int j=0;j<n;++j)for(int i=0;i<n;++i){double d=std::fabs(G[i+(size_t)j*n]-(i==j?1.0:0.0)); if(d>e)e=d;} return e;
}
static double solve(int n,int spec,double s,int which,int* st_out,int* info_out){
  std::vector<double> A; buildA(n,spec,s,A);
  double *dA,*dW,*dG; int* di;
  cudaMalloc(&dA,sizeof(double)*(size_t)n*n); cudaMalloc(&dW,sizeof(double)*n);
  cudaMalloc(&dG,sizeof(double)*(size_t)n*n); cudaMalloc(&di,sizeof(int));
  cudaMemcpy(dA,A.data(),sizeof(double)*(size_t)n*n,cudaMemcpyHostToDevice);
  cusolverStatus_t st; int lwork=0;
  if(which==0){
    cusolverDnDsyevd_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,&lwork);
    double* wk; cudaMalloc(&wk,sizeof(double)*lwork);
    st=cusolverDnDsyevd(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,wk,lwork,di);
    cudaDeviceSynchronize(); cudaFree(wk);
  } else {
    syevjInfo_t pj; cusolverDnCreateSyevjInfo(&pj);
    cusolverDnDsyevj_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,&lwork,pj);
    double* wk; cudaMalloc(&wk,sizeof(double)*lwork);
    st=cusolverDnDsyevj(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,wk,lwork,di,pj);
    cudaDeviceSynchronize(); cudaFree(wk); cusolverDnDestroySyevjInfo(pj);
  }
  int info=0; cudaMemcpy(&info,di,sizeof(int),cudaMemcpyDeviceToHost);
  std::vector<double> G; G.resize((size_t)n*n);
  double e=orth(dA,n,dG,G);
  if(st_out)*st_out=(int)st; if(info_out)*info_out=info;
  cudaFree(dA);cudaFree(dW);cudaFree(dG);cudaFree(di);
  return e;
}

int main(){
  cusolverDnCreate(&sh); cublasCreate(&cb);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (bug 7256576 characterization: repeated eigenvalues)\n",ver);
  int st,info;
  printf("\n[1] minimum n (repeated spectrum, k=-520)\n");
  for(int n : {4,5,6,7,8,9,12,16,20,24,32,48,64,128}){
    double d=solve(n,0,ldexp(1.0,-520),0,&st,&info);
    double j=solve(n,0,ldexp(1.0,-520),1,0,0);
    printf("  n=%4d syevd_orth=%.3e (st=%d info=%d)  syevj_orth=%.3e  %s\n",n,d,st,info,j, d>1e-9?"TRIGGER":"");
  }
  printf("\n[2] exact threshold k (repeated spectrum, n=8 worst case)\n");
  for(int k : {0,-200,-400,-440,-460,-470,-475,-480,-485,-490,-500,-520}){
    double d=solve(8,0,ldexp(1.0,k),0,&st,&info);
    printf("  k=%4d syevd_orth=%.3e (st=%d info=%d)  %s\n",k,d,st,info, d>1e-9?"BROKEN":"ok");
  }
  printf("\n[3] degeneracy dependence (n=32, k=-520)  0=repeated 1=distinct 2=equal\n");
  for(int spec=0;spec<3;++spec){
    double d=solve(32,spec,ldexp(1.0,-520),0,&st,&info);
    double j=solve(32,spec,ldexp(1.0,-520),1,0,0);
    printf("  spec=%d syevd_orth=%.3e (st=%d info=%d)  syevj_orth=%.3e\n",spec,d,st,info,j);
  }
  printf("\ncuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
