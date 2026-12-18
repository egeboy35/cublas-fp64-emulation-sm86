// CUB correctness sweep against exact integer invariants, at awkward sizes (tile boundaries, 2^k +/- 1).
// CCCL 3.7 from source. Any mismatch is a FLAG.
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
static int fails=0;
static void* tmp=nullptr; static size_t tmpsz=0;
static void ensure(size_t need){ if(need>tmpsz){ if(tmp)cudaFree(tmp); cudaMalloc(&tmp,need); tmpsz=need; } }

static void test_reduce(int n){
  std::vector<int> h(n,1); int* din; cudaMalloc(&din,4*(size_t)n); cudaMemcpy(din,h.data(),4*(size_t)n,cudaMemcpyHostToDevice);
  int* dout; cudaMalloc(&dout,4); size_t b=0;
  cub::DeviceReduce::Sum(nullptr,b,din,dout,n); ensure(b); cub::DeviceReduce::Sum(tmp,b,din,dout,n); cudaDeviceSynchronize();
  int s=0; cudaMemcpy(&s,dout,4,cudaMemcpyDeviceToHost);
  if(s!=n){ printf("  FLAG reduce n=%d got %d expected %d\n",n,s,n); ++fails; }
  cudaFree(din);cudaFree(dout);
}
static void test_scan(int n){
  std::vector<int> h(n,1); int* din; cudaMalloc(&din,4*(size_t)n); cudaMemcpy(din,h.data(),4*(size_t)n,cudaMemcpyHostToDevice);
  int* dout; cudaMalloc(&dout,4*(size_t)n); size_t b=0;
  cub::DeviceScan::ExclusiveSum(nullptr,b,din,dout,n); ensure(b); cub::DeviceScan::ExclusiveSum(tmp,b,din,dout,n); cudaDeviceSynchronize();
  std::vector<int> o(n); cudaMemcpy(o.data(),dout,4*(size_t)n,cudaMemcpyDeviceToHost);
  for(int i=0;i<n;++i) if(o[i]!=i){ printf("  FLAG scan n=%d idx %d got %d\n",n,i,o[i]); ++fails; break; }
  cudaFree(din);cudaFree(dout);
}
static void test_sort(int n){
  std::vector<int> h(n); for(int i=0;i<n;++i) h[i]=n-1-i; // descending
  int* din; cudaMalloc(&din,4*(size_t)n); cudaMemcpy(din,h.data(),4*(size_t)n,cudaMemcpyHostToDevice);
  int* dout; cudaMalloc(&dout,4*(size_t)n); size_t b=0;
  cub::DeviceRadixSort::SortKeys(nullptr,b,din,dout,n); ensure(b); cub::DeviceRadixSort::SortKeys(tmp,b,din,dout,n); cudaDeviceSynchronize();
  std::vector<int> o(n); cudaMemcpy(o.data(),dout,4*(size_t)n,cudaMemcpyDeviceToHost);
  for(int i=0;i<n;++i) if(o[i]!=i){ printf("  FLAG sort n=%d idx %d got %d\n",n,i,o[i]); ++fails; break; }
  cudaFree(din);cudaFree(dout);
}
static void test_segreduce(){
  std::vector<int> sizes={0,3,0,1,5,0,2}; int ns=sizes.size();
  std::vector<int> beg(ns),end(ns); int off=0; for(int k=0;k<ns;++k){ beg[k]=off; off+=sizes[k]; end[k]=off; }
  int total=off; std::vector<int> in(total,1);
  int *din,*dbeg,*dend,*dout; cudaMalloc(&din,4*(size_t)total);cudaMalloc(&dbeg,4*ns);cudaMalloc(&dend,4*ns);cudaMalloc(&dout,4*ns);
  cudaMemcpy(din,in.data(),4*(size_t)total,cudaMemcpyHostToDevice);cudaMemcpy(dbeg,beg.data(),4*ns,cudaMemcpyHostToDevice);cudaMemcpy(dend,end.data(),4*ns,cudaMemcpyHostToDevice);
  size_t b=0; cub::DeviceSegmentedReduce::Sum(nullptr,b,din,dout,ns,dbeg,dend); ensure(b);
  cub::DeviceSegmentedReduce::Sum(tmp,b,din,dout,ns,dbeg,dend); cudaDeviceSynchronize();
  std::vector<int> o(ns); cudaMemcpy(o.data(),dout,4*ns,cudaMemcpyDeviceToHost);
  for(int k=0;k<ns;++k) if(o[k]!=sizes[k]){ printf("  FLAG segreduce seg %d got %d expected %d\n",k,o[k],sizes[k]); ++fails; }
  cudaFree(din);cudaFree(dbeg);cudaFree(dend);cudaFree(dout);
}
int main(){
  printf("CUB %d  (correctness sweep)\n",CUB_VERSION);
  for(int n : {1,2,31,32,33,1023,1024,1025,2047,2048,4096,65535,65536,100000,1000000}){
    test_reduce(n); test_scan(n); test_sort(n);
  }
  test_segreduce();
  printf("CUB sweep done. fails=%d  cuda=%s\n",fails,cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
