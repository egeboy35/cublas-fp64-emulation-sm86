// E3: float inclusive scan run-to-run reproducibility, CCCL 3.3 (CUDA 13.3) vs CCCL 3.5 (CUDA 13.5).
// Default scan uses decoupled look-back; CCCL 3.5 adds determinism::run_to_run for float sums.
// usage: scan_det n runs reps
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cub/device/device_scan.cuh>
#include <cuda/stream_ref>
#include <cuda/std/execution>
#define CK(x) do{cudaError_t _e=(x); if(_e!=cudaSuccess){printf("CUDA_ERR %s line %d: %s\n",#x,__LINE__,cudaGetErrorString(_e)); exit(1);} }while(0)

__global__ void diff_count(const unsigned* a, const unsigned* b, size_t n, unsigned long long* cnt){
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) local += (a[i] != b[i]);
  if (local) atomicAdd(cnt, local);
}

int main(int argc, char** argv){
  size_t n = argc > 1 ? strtoull(argv[1], 0, 10) : 10000000; int runs = argc > 2 ? atoi(argv[2]) : 1000; int reps = argc > 3 ? atoi(argv[3]) : 50;
  std::mt19937_64 g(42); std::uniform_real_distribution<float> u(-1.f, 1.f); std::uniform_int_distribution<int> ex(-20, 20);
  std::vector<float> h(n); for (auto& x : h) x = std::ldexp(u(g), ex(g));
  float *din, *dref, *dout; unsigned long long* dcnt;
  CK(cudaMalloc(&din, n * 4)); CK(cudaMalloc(&dref, n * 4)); CK(cudaMalloc(&dout, n * 4)); CK(cudaMalloc(&dcnt, 8));
  CK(cudaMemcpy(din, h.data(), n * 4, cudaMemcpyHostToDevice));
  cudaStream_t s; CK(cudaStreamCreate(&s));
  printf("cccl=%d,n=%zu\n", CCCL_VERSION, n);

  auto env_default = cuda::std::execution::env{cuda::stream_ref{s}};
#if CCCL_VERSION >= 3005000
  auto env_r2r = cuda::std::execution::env{cuda::stream_ref{s}, cuda::execution::require(cuda::execution::determinism::run_to_run)};
#endif
  auto run_mode = [&](int mode){
    if (mode == 0) CK(cub::DeviceScan::ExclusiveSum(din, dout, n, env_default));
#if CCCL_VERSION >= 3005000
    else CK(cub::DeviceScan::ExclusiveSum(din, dout, n, env_r2r));
#endif
  };
  int modes = 1;
#if CCCL_VERSION >= 3005000
  modes = 2;
#endif
  const char* names[2] = {"default", "run_to_run"};
  for (int m = 0; m < modes; m++) {
    // reproducibility
    run_mode(m); CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(dref, dout, n * 4, cudaMemcpyDeviceToDevice));
    int differing = 0; unsigned long long maxElems = 0;
    for (int r = 0; r < runs; r++) {
      run_mode(m); CK(cudaMemsetAsync(dcnt, 0, 8, s));
      diff_count<<<512, 256, 0, s>>>((const unsigned*)dout, (const unsigned*)dref, n, dcnt);
      unsigned long long c; CK(cudaMemcpyAsync(&c, dcnt, 8, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s));
      if (c) { differing++; maxElems = std::max(maxElems, c); }
    }
    // last-element spread vs reference
    float last_ref, last; CK(cudaMemcpy(&last_ref, dref + n - 1, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&last, dout + n - 1, 4, cudaMemcpyDeviceToHost));
    // timing
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<float> t(reps);
    for (int w = 0; w < 5; w++) run_mode(m);
    for (int r = 0; r < reps; r++) { CK(cudaEventRecord(a, s)); run_mode(m); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t[r], a, b)); }
    std::sort(t.begin(), t.end());
    printf("mode=%s,runs=%d,runs_differing=%d,max_elems_differing=%llu,last_ref=%.9g,last_lastrun=%.9g,median_ms=%.4f,GBps=%.1f\n",
           names[m], runs, differing, maxElems, last_ref, last, t[reps / 2], 2.0 * n * 4 / (t[reps / 2] * 1e6));
  }
  if (modes == 2) {  // interleaved timing: default, run_to_run, default, ... (same API, same allocation path)
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> t0, t1, ratio;
    for (int r = 0; r < 2 * reps; r++) {
      float x[2];
      for (int m = 0; m < 2; m++) { CK(cudaEventRecord(a, s)); run_mode(m); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&x[m], a, b)); }
      t0.push_back(x[0]); t1.push_back(x[1]); ratio.push_back(x[1] / x[0]);
    }
    std::sort(t0.begin(), t0.end()); std::sort(t1.begin(), t1.end()); std::sort(ratio.begin(), ratio.end());
    size_t k = ratio.size();
    printf("interleaved,rounds=%zu,default_ms=%.4f,run_to_run_ms=%.4f,ratio_median=%.3f,ratio_p25=%.3f,ratio_p75=%.3f\n",
           k, t0[k / 2], t1[k / 2], ratio[k / 2], ratio[k / 4], ratio[3 * k / 4]);
  }
  return 0;
}
