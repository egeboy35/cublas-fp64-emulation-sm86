// Does the small-norm clustered-eigenvector failure appear in the BATCHED Jacobi eigensolver syevjBatched?
// Build one clustered matrix A0 (= Q diag(1+i/3) Q^T), put the identical matrix in every batch slot, scale by 2^k.
// Report ||V^T V - I|| for each distinct scale (all slots identical, so one value). syevj (unbatched) was robust;
// this checks whether the batched path differs.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <vector>

static cusolverDnHandle_t sh; static cublasHandle_t bh;
static double* up(const std::vector<double>& h){ double* d; cudaMalloc(&d,h.size()*8); cudaMemcpy(d,h.data(),h.size()*8,cudaMemcpyHostToDevice); return d; }
static double orth(int n,const std::vector<double>& V,int slot){
  std::vector<double> Vs(V.begin()+(size_t)slot*n*n, V.begin()+(size_t)(slot+1)*n*n);
  double* dV=up(Vs); double* dP; cudaMalloc(&dP,8*(size_t)n*n); double one=1,zero=0;
  cublasDgemm(bh,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,dV,n,dV,n,&zero,dP,n);
  std::vector<double> P(n*n); cudaMemcpy(P.data(),dP,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double s=0; for(int i=0;i<n;++i)for(int j=0;j<n;++j){double e=P[i+(size_t)j*n]-(i==j); s+=e*e;}
  cudaFree(dV); cudaFree(dP); return std::sqrt(s);
}
static std::vector<double> build(int n){
  std::vector<double> d(n); for(int i=0;i<n;++i) d[i]=1.0+i/3;
  std::vector<double> A((size_t)n*n); double c=2.0/n;
  for(int i=0;i<n;++i)for(int j=0;j<n;++j){ double acc=0;
    for(int p=0;p<n;++p){ double qip=(i==p?1.0:0.0)-c, qpj=(p==j?1.0:0.0)-c; acc+=qip*d[p]*qpj; }
    A[i+(size_t)j*n]=acc; }
  return A;
}
int main(){
  cusolverDnCreate(&sh); cublasCreate(&bh);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (syevjBatched small-norm clustered)\n",ver);
  const int n=32, batch=4; auto A0=build(n);
  for(int k : {0,-480,-500,-520}){
    double s=ldexp(1.0,k);
    std::vector<double> A((size_t)n*n*batch);
    for(int b=0;b<batch;++b) for(int i=0;i<n*n;++i) A[(size_t)b*n*n+i]=A0[i]*s;
    double* dA=up(A); double* dW; cudaMalloc(&dW,8*(size_t)n*batch); int* di; cudaMalloc(&di,4*batch); int lw=0;
    syevjInfo_t par; cusolverDnCreateSyevjInfo(&par);
    cusolverDnDsyevjBatched_bufferSize(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,&lw,par,batch);
    double* w; cudaMalloc(&w,8*(size_t)lw);
    cusolverStatus_t st=cusolverDnDsyevjBatched(sh,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,dA,n,dW,w,lw,di,par,batch);
    cudaDeviceSynchronize();
    std::vector<int> info(batch); cudaMemcpy(info.data(),di,4*batch,cudaMemcpyDeviceToHost);
    std::vector<double> V((size_t)n*n*batch); cudaMemcpy(V.data(),dA,8*(size_t)n*n*batch,cudaMemcpyDeviceToHost);
    double o=orth(n,V,0);
    printf("  syevjBatched k=%4d st=%d info[0]=%d  ||V^T V - I||=%.3g%s\n",k,(int)st,info[0],o,o>1e-10?"  <-- BAD":"");
    cudaFree(dA);cudaFree(dW);cudaFree(di);cudaFree(w); cusolverDnDestroySyevjInfo(par);
  }
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
