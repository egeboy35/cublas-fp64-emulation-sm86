// cuda::std::ilogb / logb for subnormal float and double (and __half / __nv_bfloat16), host and device,
// against libm (std::ilogb / std::logb on the host).
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cfloat>

struct R { int il; double lb; };

template <class T>
__host__ __device__ R eval(T x) { return R{cuda::std::ilogb(x), (double) cuda::std::logb(x)}; }

template <class T>
__global__ void k(const T* x, R* r, int n) { int i = threadIdx.x; if (i < n) r[i] = eval(x[i]); }

template <class T>
void check(const char* name, const T* xs, const double* xd, int n)
{
  T* dx; R* dr; R dres[64];
  cudaMalloc(&dx, n * sizeof(T)); cudaMalloc(&dr, n * sizeof(R));
  cudaMemcpy(dx, xs, n * sizeof(T), cudaMemcpyHostToDevice);
  k<T><<<1, 64>>>(dx, dr, n);
  cudaMemcpy(dres, dr, n * sizeof(R), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
  {
    R h = eval(xs[i]);
    int want_il = std::ilogb(xd[i]);
    double want_lb = std::logb(xd[i]);
    bool ok = h.il == want_il && h.lb == want_lb && dres[i].il == want_il && dres[i].lb == want_lb;
    printf("%-7s %-6s x=%-13.6g ilogb host %11d device %11d (want %5d)   logb host %6g device %6g (want %g)\n", ok ? "ok" : "WRONG",
           name, xd[i], h.il, dres[i].il, want_il, h.lb, dres[i].lb, want_lb);
  }
  cudaFree(dx); cudaFree(dr);
}

int main()
{
  {
    float xs[] = {FLT_MIN, FLT_MIN / 2, FLT_TRUE_MIN, 3 * FLT_TRUE_MIN, -FLT_TRUE_MIN, 1.0f};
    double xd[6]; for (int i = 0; i < 6; ++i) xd[i] = xs[i];
    check("float", xs, xd, 6);
  }
  {
    double xs[] = {DBL_MIN, DBL_MIN / 2, DBL_TRUE_MIN, 1e-310, -DBL_TRUE_MIN, 1.0};
    check("double", xs, xs, 6);
  }
  {
    unsigned short b[] = {0x0400, 0x0200, 0x0001, 0x0003, 0x8001};
    __half xs[5]; double xd[5];
    for (int i = 0; i < 5; ++i) { xs[i] = cuda::std::bit_cast<__half>(b[i]); xd[i] = __half2float(xs[i]); }
    check("half", xs, xd, 5);
  }
  {
    unsigned short b[] = {0x0080, 0x0040, 0x0001, 0x8001};
    __nv_bfloat16 xs[4]; double xd[4];
    for (int i = 0; i < 4; ++i) { xs[i] = cuda::std::bit_cast<__nv_bfloat16>(b[i]); xd[i] = __bfloat162float(xs[i]); }
    check("bf16", xs, xd, 4);
  }
}
