// cuSPARSE structural-consistency perspective: the SAME mathematical matrix via different representations must
// give the SAME SpMV result. Checks, for random sparse A (m x n):
//   (1) CSR(A, op=N)  ==  COO(A, op=N)                 same matrix, two formats
//   (2) CSR(A, op=T)  ==  CSR(A^T explicitly, op=N)    transpose flag vs explicitly transposed matrix
// A mismatch between representations of the same operator is a correctness bug.
#include <cuda_runtime.h>
#include <cusparse.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937_64 rng(31);
#define CS(x) do{ cusparseStatus_t s_=(x); if(s_!=CUSPARSE_STATUS_SUCCESS){ printf("cusparse err %d line %d\n",(int)s_,__LINE__);} }while(0)

struct Csr{ int m,n,nnz; std::vector<int> rp,ci; std::vector<double> v; };

static Csr rand_csr(int m,int n,double p){
  Csr c; c.m=m; c.n=n; c.rp.push_back(0);
  std::uniform_real_distribution<double> U(0,1), V(-1,1);
  for(int i=0;i<m;++i){ for(int j=0;j<n;++j) if(U(rng)<p){ c.ci.push_back(j); c.v.push_back(V(rng)); } c.rp.push_back((int)c.ci.size()); }
  c.nnz=(int)c.ci.size(); return c;
}
static Csr transpose(const Csr& a){
  Csr t; t.m=a.n; t.n=a.m; t.nnz=a.nnz; t.rp.assign(a.n+1,0);
  for(int k=0;k<a.nnz;++k) t.rp[a.ci[k]+1]++;
  for(int i=0;i<a.n;++i) t.rp[i+1]+=t.rp[i];
  t.ci.assign(a.nnz,0); t.v.assign(a.nnz,0.0);
  std::vector<int> off(t.rp.begin(),t.rp.end());
  for(int i=0;i<a.m;++i) for(int k=a.rp[i];k<a.rp[i+1];++k){ int col=a.ci[k]; int d=off[col]++; t.ci[d]=i; t.v[d]=a.v[k]; }
  return t;
}
template<class T> T* up(const std::vector<T>& h){ T* d; cudaMalloc(&d,std::max<size_t>(h.size(),1)*sizeof(T)); cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice); return d; }

static cusparseHandle_t H;

static std::vector<double> spmv_csr(const Csr& c,const std::vector<double>& x,cusparseOperation_t op){
  int ylen = (op==CUSPARSE_OPERATION_NON_TRANSPOSE)? c.m : c.n;
  int xlen = (op==CUSPARSE_OPERATION_NON_TRANSPOSE)? c.n : c.m;
  int *drp=up(c.rp), *dci=up(c.ci); double* dv=up(c.v); double* dx=up(x);
  std::vector<double> y(ylen,0.0); double* dy=up(y);
  cusparseSpMatDescr_t A; cusparseCreateCsr(&A,c.m,c.n,c.nnz,drp,dci,dv,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F);
  cusparseDnVecDescr_t vx,vy; cusparseCreateDnVec(&vx,xlen,dx,CUDA_R_64F); cusparseCreateDnVec(&vy,ylen,dy,CUDA_R_64F);
  double one=1.0,zero=0.0; size_t bs=0;
  CS(cusparseSpMV_bufferSize(H,op,&one,A,vx,&zero,vy,CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,&bs));
  void* buf; cudaMalloc(&buf,bs?bs:1);
  CS(cusparseSpMV(H,op,&one,A,vx,&zero,vy,CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,buf));
  cudaMemcpy(y.data(),dy,ylen*8,cudaMemcpyDeviceToHost);
  cusparseDestroySpMat(A); cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vy);
  cudaFree(drp);cudaFree(dci);cudaFree(dv);cudaFree(dx);cudaFree(dy);cudaFree(buf); return y;
}
static std::vector<double> spmv_coo(const Csr& c,const std::vector<double>& x){
  std::vector<int> ri; for(int i=0;i<c.m;++i) for(int k=c.rp[i];k<c.rp[i+1];++k) ri.push_back(i);
  int *dri=up(ri), *dci=up(c.ci); double* dv=up(c.v); double* dx=up(x);
  std::vector<double> y(c.m,0.0); double* dy=up(y);
  cusparseSpMatDescr_t A; cusparseCreateCoo(&A,c.m,c.n,c.nnz,dri,dci,dv,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F);
  cusparseDnVecDescr_t vx,vy; cusparseCreateDnVec(&vx,c.n,dx,CUDA_R_64F); cusparseCreateDnVec(&vy,c.m,dy,CUDA_R_64F);
  double one=1.0,zero=0.0; size_t bs=0;
  CS(cusparseSpMV_bufferSize(H,CUSPARSE_OPERATION_NON_TRANSPOSE,&one,A,vx,&zero,vy,CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,&bs));
  void* buf; cudaMalloc(&buf,bs?bs:1);
  CS(cusparseSpMV(H,CUSPARSE_OPERATION_NON_TRANSPOSE,&one,A,vx,&zero,vy,CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,buf));
  cudaMemcpy(y.data(),dy,c.m*8,cudaMemcpyDeviceToHost);
  cusparseDestroySpMat(A); cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vy);
  cudaFree(dri);cudaFree(dci);cudaFree(dv);cudaFree(dx);cudaFree(dy);cudaFree(buf); return y;
}
static double maxdiff(const std::vector<double>& a,const std::vector<double>& b){
  double w=0; for(size_t i=0;i<a.size();++i){ double r=std::fabs(a[i]-b[i])/(std::fabs(a[i])+std::fabs(b[i])+1e-300); if(std::isnan(a[i])||std::isnan(b[i])) r=1e30; if(r>w) w=r; } return w;
}

int main(){
  cusparseCreate(&H);
  int ver=0; cusparseGetVersion(H,&ver); printf("cuSPARSE %d  (representation-equivalence SpMV)\n",ver);
  int shapes[][2]={{64,64},{128,256},{256,128},{1000,1000},{33,97},{2000,500},{1,500},{500,1}};
  double dens[]={0.01,0.05,0.2};
  int tests=0, flagged=0;
  for(auto& s:shapes) for(double p:dens){
    Csr A=rand_csr(s[0],s[1],p); Csr At=transpose(A);
    std::vector<double> x(A.n), xt(A.m);
    std::uniform_real_distribution<double> V(-1,1); for(auto& z:x) z=V(rng); for(auto& z:xt) z=V(rng);
    double d1=maxdiff(spmv_csr(A,x,CUSPARSE_OPERATION_NON_TRANSPOSE), spmv_coo(A,x));
    double d2=maxdiff(spmv_csr(A,xt,CUSPARSE_OPERATION_TRANSPOSE), spmv_csr(At,xt,CUSPARSE_OPERATION_NON_TRANSPOSE));
    tests+=2;
    const double tol=1e-12;
    if(d1>tol){ ++flagged; if(flagged<=40) printf("FLAG CSR-vs-COO     m=%d n=%d p=%.2f: maxrel=%.3g\n",s[0],s[1],p,d1); }
    if(d2>tol){ ++flagged; if(flagged<=40) printf("FLAG T-flag-vs-expl m=%d n=%d p=%.2f: maxrel=%.3g\n",s[0],s[1],p,d2); }
  }
  printf("cuda: %s\ntests %d flagged %d\n",cudaGetErrorString(cudaDeviceSynchronize()),tests,flagged);
  return 0;
}
