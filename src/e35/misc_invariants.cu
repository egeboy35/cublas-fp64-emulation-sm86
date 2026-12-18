// Different invariants, outside the deflation class:
// (1) potrf uplo-invariance: factoring an SPD matrix as LOWER (L L^T) or UPPER (U^T U) must both reconstruct A.
// (2) matrix inverse via getrf+getrs(I): A * inv(A) must be I.
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
static cusolverDnHandle_t sh; static cublasHandle_t cb;
static void buildSPD(int n,std::vector<double>&A){ // A = Q diag(1+i/3.0) Q^T, well-conditioned SPD, scale 1
  std::vector<double> D(n); double sumD=0; for(int i=0;i<n;++i){D[i]=1.0+i/3.0;sumD+=D[i];}
  A.assign((size_t)n*n,0.0);
  for(int j=0;j<n;++j)for(int i=0;i<n;++i) A[i+(size_t)j*n]=((i==j)?D[i]:0.0)-(2.0/n)*(D[i]+D[j])+(4.0/((double)n*n))*sumD;
}
static double reconErr_potrf(int n,int uplo){ // uplo: 0 lower, 1 upper
  std::vector<double>A;buildSPD(n,A);
  double*dA;cudaMalloc(&dA,8*(size_t)n*n);cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  int*di;cudaMalloc(&di,4);int lw=0;
  cublasFillMode_t u = uplo?CUBLAS_FILL_MODE_UPPER:CUBLAS_FILL_MODE_LOWER;
  cusolverDnDpotrf_bufferSize(sh,u,n,dA,n,&lw);double*w;cudaMalloc(&w,8*(size_t)lw);
  cusolverDnDpotrf(sh,u,n,dA,n,w,lw,di);cudaDeviceSynchronize();
  std::vector<double>F((size_t)n*n);cudaMemcpy(F.data(),dA,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  // zero the unused triangle, then recon: lower -> L L^T ; upper -> U^T U
  std::vector<double>L((size_t)n*n,0.0);
  for(int j=0;j<n;++j)for(int i=0;i<n;++i){ if(uplo==0 && i>=j) L[i+(size_t)j*n]=F[i+(size_t)j*n]; if(uplo==1 && i<=j) L[i+(size_t)j*n]=F[i+(size_t)j*n]; }
  double*dL,*dR;cudaMalloc(&dL,8*(size_t)n*n);cudaMalloc(&dR,8*(size_t)n*n);cudaMemcpy(dL,L.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  double one=1,zero=0;
  if(uplo==0) cublasDgemm(cb,CUBLAS_OP_N,CUBLAS_OP_T,n,n,n,&one,dL,n,dL,n,&zero,dR,n); // L L^T
  else        cublasDgemm(cb,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,dL,n,dL,n,&zero,dR,n); // U^T U
  std::vector<double>R((size_t)n*n);cudaMemcpy(R.data(),dR,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double num=0,den=0;for(size_t t=0;t<A.size();++t){double d=R[t]-A[t];num+=d*d;den+=A[t]*A[t];}
  cudaFree(dA);cudaFree(di);cudaFree(w);cudaFree(dL);cudaFree(dR); return std::sqrt(num/den);
}
static double invErr(int n){
  std::vector<double>A;buildSPD(n,A);
  double*dA;cudaMalloc(&dA,8*(size_t)n*n);cudaMemcpy(dA,A.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  std::vector<double>I((size_t)n*n,0.0);for(int i=0;i<n;++i)I[i+(size_t)i*n]=1.0;
  double*dB;cudaMalloc(&dB,8*(size_t)n*n);cudaMemcpy(dB,I.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  int*dip;cudaMalloc(&dip,4*n);int*di;cudaMalloc(&di,4);int lw=0;
  cusolverDnDgetrf_bufferSize(sh,n,n,dA,n,&lw);double*w;cudaMalloc(&w,8*(size_t)lw);
  cusolverDnDgetrf(sh,n,n,dA,n,w,dip,di);
  cusolverDnDgetrs(sh,CUBLAS_OP_N,n,n,dA,n,dip,dB,n,di);cudaDeviceSynchronize(); // dB = inv(A)
  // check A * inv(A) == I
  std::vector<double>Ao;buildSPD(n,Ao);double*dAo;cudaMalloc(&dAo,8*(size_t)n*n);cudaMemcpy(dAo,Ao.data(),8*(size_t)n*n,cudaMemcpyHostToDevice);
  double*dP;cudaMalloc(&dP,8*(size_t)n*n);double one=1,zero=0;
  cublasDgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,n,n,n,&one,dAo,n,dB,n,&zero,dP,n);
  std::vector<double>P((size_t)n*n);cudaMemcpy(P.data(),dP,8*(size_t)n*n,cudaMemcpyDeviceToHost);
  double e=0;for(int j=0;j<n;++j)for(int i=0;i<n;++i){double d=std::fabs(P[i+(size_t)j*n]-(i==j?1.0:0.0));if(d>e)e=d;}
  cudaFree(dA);cudaFree(dB);cudaFree(dip);cudaFree(di);cudaFree(w);cudaFree(dAo);cudaFree(dP); return e;
}
int main(){
  cusolverDnCreate(&sh);cublasCreate(&cb);
  int ver=0;cusolverGetVersion(&ver);printf("cuSOLVER %d  (misc invariants)\n",ver);
  for(int n : {128}){
    double el=reconErr_potrf(n,0), eu=reconErr_potrf(n,1);
    printf("  potrf n=%d LOWER recon=%.3e  UPPER recon=%.3e  %s\n",n,el,eu,(el>1e-12||eu>1e-12)?"FLAG":"");
    double ie=invErr(n);
    printf("  inverse n=%d ||A*inv - I||=%.3e  %s\n",n,ie,ie>1e-9?"FLAG":"");
  }
  printf("cuda: %s\n",cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
