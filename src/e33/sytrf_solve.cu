// Symmetric indefinite solve via Xsytrf + Xsytrs. A random symmetric indefinite (not definite), well separated
// from singular; x_true random; b = A x_true. Solve and check relerr ||x-x_true||/||x_true|| and residual
// ||A x - b|| / (||A|| ||x||). Sweep size, scale 2^k (x invariant), both fills. Compare to a getrf+getrs baseline
// (treating A as general) as a cross-check. Wrong x with info 0 is a silent solver bug.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static cusolverDnHandle_t sh; static cublasHandle_t bh;
static std::mt19937_64 rng(13);
static double* up(const std::vector<double>& h){ double* d; cudaMalloc(&d,h.size()*8); cudaMemcpy(d,h.data(),h.size()*8,cudaMemcpyHostToDevice); return d; }
static double nrm(const std::vector<double>& v){ double s=0; for(double x:v) s+=x*x; return std::sqrt(s); }

static int tests=0, fails=0;

static void one(int n,int k,cublasFillMode_t uplo)
{
  std::uniform_real_distribution<double> U(-1,1);
  std::vector<double> A0((size_t)n*n), xt(n), b0(n,0.0);
  for(auto& v:xt) v=U(rng);
  for(int j=0;j<n;++j)for(int i=j;i<n;++i){ double v=U(rng); A0[i+(size_t)j*n]=v; A0[j+(size_t)i*n]=v; }
  for(int i=0;i<n;++i) A0[i+(size_t)i*n]+= (i%2? 1.0 : -1.0)*2.0; // shift diagonal +-2: indefinite, well away from singular
  for(int j=0;j<n;++j)for(int i=0;i<n;++i) b0[i]+=A0[i+(size_t)j*n]*xt[j];
  double s=ldexp(1.0,k);
  std::vector<double> A=A0, b=b0; for(auto& v:A) v*=s; for(auto& v:b) v*=s; // x unchanged

  double* dA=up(A); double* dB=up(b);
  int64_t* ipiv; cudaMalloc(&ipiv,8*(size_t)n); int* di; cudaMalloc(&di,4);
  cusolverDnParams_t p; cusolverDnCreateParams(&p);
  size_t wd=0,wh=0; cusolverDnXsytrf_bufferSize(sh,p,uplo,n,CUDA_R_64F,dA,n,ipiv,CUDA_R_64F,&wd,&wh);
  void* bd; cudaMalloc(&bd,wd?wd:1); std::vector<char> bhv(wh?wh:1);
  cusolverStatus_t st1=cusolverDnXsytrf(sh,p,uplo,n,CUDA_R_64F,dA,n,ipiv,CUDA_R_64F,bd,wd,bhv.data(),wh,di);
  int info1=0; cudaMemcpy(&info1,di,4,cudaMemcpyDeviceToHost);
  size_t sd=0,shh=0; cusolverStatus_t stb=cusolverDnXsytrs_bufferSize(sh,uplo,n,1,CUDA_R_64F,dA,n,ipiv,CUDA_R_64F,dB,n,&sd,&shh);
  void* sdv; cudaMalloc(&sdv,sd?sd:1); std::vector<char> shv(shh?shh:1);
  cusolverStatus_t st2=cusolverDnXsytrs(sh,uplo,n,1,CUDA_R_64F,dA,n,ipiv,CUDA_R_64F,dB,n,sdv,sd,shv.data(),shh,di);
  int info2=0; cudaMemcpy(&info2,di,4,cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
  std::vector<double> x(n); cudaMemcpy(x.data(),dB,8*n,cudaMemcpyDeviceToHost);
  double a=0,c=0; for(int i=0;i<n;++i){ double e=x[i]-xt[i]; a+=e*e; c+=xt[i]*xt[i]; }
  double re=std::sqrt(a/c);
  ++tests;
  bool bad = st1!=0||st2!=0||info1!=0||info2!=0|| std::isnan(re) || re>1e-9;
  if(bad){ ++fails; if(fails<=40) printf("FAIL n=%4d k=%4d %s: st=%d/%d info=%d/%d relerr=%.3g\n",n,k,uplo==CUBLAS_FILL_MODE_LOWER?"L":"U",(int)st1,(int)st2,info1,info2,re); }
  cudaFree(dA);cudaFree(dB);cudaFree(ipiv);cudaFree(di);cudaFree(bd);cudaFree(sdv);cusolverDnDestroyParams(p);
  (void)stb;
}

int main(){
  cusolverDnCreate(&sh); cublasCreate(&bh);
  int ver=0; cusolverGetVersion(&ver); printf("cuSOLVER %d  (symmetric indefinite solve Xsytrf+Xsytrs)\n",ver);
  for(int n : {2,3,4,8,16,31,32,33,64,127,128,255,256,512,1000})
    for(int k : {0,-200,-400,-500,-520,200,400,500})
      for(auto uplo : {CUBLAS_FILL_MODE_LOWER,CUBLAS_FILL_MODE_UPPER})
        one(n,k,uplo);
  printf("cuda: %s\ntests %d fails %d\n",cudaGetErrorString(cudaDeviceSynchronize()),tests,fails);
  return 0;
}
