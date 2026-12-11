// E1: CUDA 13.5 cycle-based intrinsics (__sin2pif, __cos2pif) vs older ways to compute sin(2*pi*x) in float.
// Accuracy vs a double reference sinpi(2x); throughput in a compute-bound loop.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t _e=(x); if(_e!=cudaSuccess){printf("CUDA_ERR %s line %d: %s\n",#x,__LINE__,cudaGetErrorString(_e)); exit(1);} }while(0)
#define TWO_PI_F 6.28318530717958647692f

template <int F> __device__ __forceinline__ float fsin(float x){
  if (F == 0) return __sin2pif(x);             // new in 13.5, input in cycles
  if (F == 1) return __sinf(TWO_PI_F * x);     // fast intrinsic, radians
  if (F == 2) return sinpif(2.0f * x);         // accurate, pi-scaled
  return sinf(TWO_PI_F * x);                   // accurate, radians
}
template <int F> __global__ void eval(const float* x, float* y, size_t n){
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) y[i] = fsin<F>(x[i]);
}
__global__ void ref(const float* x, double* y, size_t n){
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i < n) y[i] = sinpi(2.0 * (double)x[i]);
}
template <int F> __global__ void bench(const float* x, float* out, int iters){
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; float v = x[i], acc = 0.f;
  #pragma unroll 8
  for (int k = 0; k < iters; k++) { acc += fsin<F>(v); v += 1.0e-3f; }
  out[i] = acc;
}
static double ulp_err(float got, double want){
  float wf = (float)want; if (wf == 0.f) return fabs((double)got) / 1.4e-45;
  double u = fabs((double)nextafterf(fabsf(wf), INFINITY) - fabs((double)wf)); return fabs((double)got - want) / u;
}
int main(){
  const size_t n = 1 << 24;
  const char* names[4] = {"__sin2pif(x)", "__sinf(2pi*x)", "sinpif(2x)", "sinf(2pi*x)"};
  float *dx, *dy; double* dr; CK(cudaMalloc(&dx, n * 4)); CK(cudaMalloc(&dy, n * 4)); CK(cudaMalloc(&dr, n * 8));
  std::vector<float> hx(n), hy(n); std::vector<double> hr(n);
  const double ranges[4] = {1.0, 100.0, 1.0e4, 1.0e6};
  printf("range,function,max_abs_err,mean_abs_err,max_ulp,median_ulp\n");
  for (double R : ranges) {
    for (size_t i = 0; i < n; i++) hx[i] = (float)(-R + 2.0 * R * ((double)i + 0.5) / n);
    CK(cudaMemcpy(dx, hx.data(), n * 4, cudaMemcpyHostToDevice));
    ref<<<(n + 255) / 256, 256>>>(dx, dr, n); CK(cudaMemcpy(hr.data(), dr, n * 8, cudaMemcpyDeviceToHost));
    for (int f = 0; f < 4; f++) {
      if (f == 0) eval<0><<<(n + 255) / 256, 256>>>(dx, dy, n); else if (f == 1) eval<1><<<(n + 255) / 256, 256>>>(dx, dy, n);
      else if (f == 2) eval<2><<<(n + 255) / 256, 256>>>(dx, dy, n); else eval<3><<<(n + 255) / 256, 256>>>(dx, dy, n);
      CK(cudaMemcpy(hy.data(), dy, n * 4, cudaMemcpyDeviceToHost));
      double maxa = 0, suma = 0; std::vector<double> u(n);
      for (size_t i = 0; i < n; i++) { double a = fabs((double)hy[i] - hr[i]); maxa = std::max(maxa, a); suma += a; u[i] = ulp_err(hy[i], hr[i]); }
      std::nth_element(u.begin(), u.begin() + n / 2, u.end()); double medu = u[n / 2]; double maxu = *std::max_element(u.begin(), u.end());
      printf("%g,%s,%.3e,%.3e,%.3g,%.3g\n", R, names[f], maxa, suma / n, maxu, medu);
    }
  }
  // throughput: 2^24 threads x 512 evaluations
  const int iters = 512; cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  printf("function,median_ms,Gevals_per_s\n");
  for (int f = 0; f < 4; f++) {
    std::vector<float> t(15);
    for (int r = -2; r < 15; r++) {
      CK(cudaEventRecord(a));
      if (f == 0) bench<0><<<n / 256, 256>>>(dx, dy, iters); else if (f == 1) bench<1><<<n / 256, 256>>>(dx, dy, iters);
      else if (f == 2) bench<2><<<n / 256, 256>>>(dx, dy, iters); else bench<3><<<n / 256, 256>>>(dx, dy, iters);
      CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); if (r >= 0) CK(cudaEventElapsedTime(&t[r], a, b));
    }
    std::sort(t.begin(), t.end()); double ms = t[7];
    printf("%s,%.3f,%.1f\n", names[f], ms, (double)n * iters / (ms * 1e6));
  }
  return 0;
}
