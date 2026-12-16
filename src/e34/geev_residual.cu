// Non-symmetric eigensolver cusolverDnXgeev: right-eigenvector residual ||A v - lambda v|| / (||A|| ||v||) for
// every eigenpair of a random real matrix, across sizes and scale 2^k. Residual should be a few hundred eps.
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937_64 rng(41);
static cusolverDnHandle_t sh;
static int tests=0, fails=0;

int main(){
  cusolverDnCreate(&sh);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (Xgeev right-eigenvector residuals)\n",ver);
  std::uniform_real_distribution<double> U(-1,1);
  for(int n : {2,3,8,16,32,64,128,256}){
    std::vector<double> A0((size_t)n*n);
    for(auto& x:A0) x=U(rng);
    for(int k : {0,-300,-500,-520,300,500}){
      double s=ldexp(1.0,k);
      std::vector<double> A((size_t)n*n); for(size_t i=0;i<A.size();++i) A[i]=A0[i]*s;
      double* dA; cudaMalloc(&dA,8*(size_t)n*n); cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
      cuDoubleComplex* dW; cudaMalloc(&dW,16*(size_t)n);
      cuDoubleComplex* dVR; cudaMalloc(&dVR,16*(size_t)n*n);
      int* di; cudaMalloc(&di,4);
      cusolverDnParams_t p; cusolverDnCreateParams(&p);
      size_t wd=0,wh=0;
      cusolverDnXgeev_bufferSize(sh,p,CUSOLVER_EIG_MODE_NOVECTOR,CUSOLVER_EIG_MODE_VECTOR,n,CUDA_R_64F,dA,n,
        CUDA_C_64F,dW,CUDA_C_64F,nullptr,1,CUDA_C_64F,dVR,n,CUDA_R_64F,&wd,&wh);
      void* bd; cudaMalloc(&bd,wd?wd:1); std::vector<char> bh(wh?wh:1);
      cusolverStatus_t st=cusolverDnXgeev(sh,p,CUSOLVER_EIG_MODE_NOVECTOR,CUSOLVER_EIG_MODE_VECTOR,n,CUDA_R_64F,dA,n,
        CUDA_C_64F,dW,CUDA_C_64F,nullptr,1,CUDA_C_64F,dVR,n,CUDA_R_64F,bd,wd,bh.data(),wh,di);
      cudaDeviceSynchronize();
      int info=0; cudaMemcpy(&info,di,4,cudaMemcpyDeviceToHost);
      std::vector<cuDoubleComplex> W(n), VR((size_t)n*n);
      cudaMemcpy(W.data(),dW,16*(size_t)n,cudaMemcpyDeviceToHost);
      cudaMemcpy(VR.data(),dVR,16*(size_t)n*n,cudaMemcpyDeviceToHost);
      // ||A||_F
      double af=0; for(double x:A) af+=x*x; af=std::sqrt(af);
      double worst=0; bool nan=false;
      for(int j=0;j<n;++j){
        double vn=0, rn=0;
        for(int i=0;i<n;++i){ cuDoubleComplex v=VR[i+(size_t)j*n]; vn+=v.x*v.x+v.y*v.y; }
        vn=std::sqrt(vn);
        for(int i=0;i<n;++i){
          double rr=0, ri=0; // (A v)_i
          for(int t=0;t<n;++t){ cuDoubleComplex v=VR[t+(size_t)j*n]; rr+=A[i+(size_t)t*n]*v.x; ri+=A[i+(size_t)t*n]*v.y; }
          cuDoubleComplex vi=VR[i+(size_t)j*n], lam=W[j];
          double lr = lam.x*vi.x - lam.y*vi.y, li = lam.x*vi.y + lam.y*vi.x; // lambda*v
          double er=rr-lr, ei=ri-li; rn+=er*er+ei*ei;
          if(std::isnan(rr)||std::isnan(ri)) nan=true;
        }
        double rel = std::sqrt(rn)/(af*vn+1e-300);
        if(rel>worst) worst=rel;
      }
      ++tests;
      bool bad = st!=0||info!=0||nan||worst>1e-9;
      if(bad){ ++fails; if(fails<=40) printf("FAIL n=%4d k=%4d: st=%d info=%d worst_resid=%.3g%s\n",n,k,(int)st,info,worst,nan?" NAN":""); }
      cudaFree(dA);cudaFree(dW);cudaFree(dVR);cudaFree(di);cudaFree(bd);cusolverDnDestroyParams(p);
    }
  }
  printf("cuda: %s\ntests %d fails %d\n",cudaGetErrorString(cudaDeviceSynchronize()),tests,fails);
  return 0;
}
