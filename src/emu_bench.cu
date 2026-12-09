// T1: native FP64 DGEMM vs cuBLAS fixed-point FP64 emulation (Ozaki) on sm_86
// usage: emu_bench n mode e reps
//   mode 0: entries U(-1,1); mode 1: U(-1,1) * 2^U{-e..e} (wide exponent range)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do{cudaError_t _e=(x); if(_e!=cudaSuccess){printf("CUDA_ERR %s line %d: %s\n",#x,__LINE__,cudaGetErrorString(_e)); exit(1);} }while(0)
#define CB(x) do{cublasStatus_t _s=(x); if(_s!=CUBLAS_STATUS_SUCCESS){printf("CUBLAS_ERR %s line %d: %d\n",#x,__LINE__,(int)_s); exit(1);} }while(0)

struct Cfg { const char* name; int emu; cublasEmulationStrategy_t strat; int fixedBits; };

static void fill(std::vector<double>& v, int mode, int e, std::mt19937_64& g){
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::uniform_int_distribution<int> ex(-e, e);
  for (auto& x : v) { double m = u(g); x = (mode == 0) ? m : std::ldexp(m, ex(g)); }
}

static void apply(cublasHandle_t h, const Cfg& c){
  if (!c.emu) { CB(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH)); return; }
  CB(cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  CB(cublasSetEmulationStrategy(h, c.strat));
  if (c.fixedBits > 0) {
    CB(cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
    CB(cublasSetFixedPointEmulationMaxMantissaBitCount(h, c.fixedBits));
  } else {
    CB(cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
  }
}

int main(int argc, char** argv){
  int n = argc > 1 ? atoi(argv[1]) : 2048;
  int mode = argc > 2 ? atoi(argv[2]) : 0;
  int e = argc > 3 ? atoi(argv[3]) : 0;
  int reps = argc > 4 ? atoi(argv[4]) : 10;
  size_t N = (size_t)n * n;
  std::mt19937_64 g(12345);
  std::vector<double> hA(N), hB(N), hC(N);
  fill(hA, mode, e, g); fill(hB, mode, e, g);

  double *dA, *dB, *dC;
  CK(cudaMalloc(&dA, N * 8)); CK(cudaMalloc(&dB, N * 8)); CK(cudaMalloc(&dC, N * 8));
  CK(cudaMemcpy(dA, hA.data(), N * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, hB.data(), N * 8, cudaMemcpyHostToDevice));

  cublasHandle_t h; CB(cublasCreate(&h));
  size_t wsz = (size_t)1 << 30; void* ws; CK(cudaMalloc(&ws, wsz)); CB(cublasSetWorkspace(h, ws, wsz));

  // sampled long-double reference (column-major: C(i,j) = sum_k A(i,k) B(k,j))
  const int S = 2000; std::vector<int> si(S), sj(S); std::vector<long double> ref(S), aref(S);
  std::uniform_int_distribution<int> ui(0, n - 1);
  for (int s = 0; s < S; s++) {
    si[s] = ui(g); sj[s] = ui(g); long double acc = 0, aacc = 0;
    for (int k = 0; k < n; k++) {
      long double a = hA[(size_t)k * n + si[s]], b = hB[(size_t)sj[s] * n + k];
      acc += a * b; aacc += fabsl(a * b);
    }
    ref[s] = acc; aref[s] = aacc;
  }
  const double eps = std::ldexp(1.0, -53);

  std::vector<Cfg> cfgs = {
    {"native", 0, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0},
    {"emu_default_dyn", 1, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0},
    {"emu_eager_dyn", 1, CUBLAS_EMULATION_STRATEGY_EAGER, 0},
    {"emu_eager_fix23", 1, CUBLAS_EMULATION_STRATEGY_EAGER, 23},
    {"emu_eager_fix31", 1, CUBLAS_EMULATION_STRATEGY_EAGER, 31},
    {"emu_eager_fix39", 1, CUBLAS_EMULATION_STRATEGY_EAGER, 39},
    {"emu_eager_fix47", 1, CUBLAS_EMULATION_STRATEGY_EAGER, 47},
    {"emu_eager_fix55", 1, CUBLAS_EMULATION_STRATEGY_EAGER, 55},
    {"emu_eager_fix63", 1, CUBLAS_EMULATION_STRATEGY_EAGER, 63},
    {"emu_eager_fix71", 1, CUBLAS_EMULATION_STRATEGY_EAGER, 71},
  };

  double one = 1.0, zero = 0.0;
  cudaEvent_t t0, t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  printf("n,mode,e,config,median_ms,min_ms,max_ms,gflops,err_max_eps,err_median_eps\n");
  for (auto& c : cfgs) {
    apply(h, c);
    for (int w = 0; w < 2; w++) CB(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n));
    CK(cudaDeviceSynchronize());
    std::vector<float> ts(reps);
    for (int r = 0; r < reps; r++) {
      CK(cudaEventRecord(t0));
      CB(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n));
      CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
      CK(cudaEventElapsedTime(&ts[r], t0, t1));
    }
    std::vector<float> s = ts; std::sort(s.begin(), s.end());
    double med = s[reps / 2];
    CK(cudaMemcpy(hC.data(), dC, N * 8, cudaMemcpyDeviceToHost));
    std::vector<double> errs(S);
    for (int k = 0; k < S; k++) {
      long double d = fabsl((long double)hC[(size_t)sj[k] * n + si[k]] - ref[k]);
      errs[k] = (double)(d / aref[k]) / eps;
    }
    std::sort(errs.begin(), errs.end());
    printf("%d,%d,%d,%s,%.3f,%.3f,%.3f,%.1f,%.4g,%.4g\n", n, mode, e, c.name, med, s[0], s[reps - 1],
           2.0 * n * (double)n * n / (med * 1e6), errs[S - 1], errs[S / 2]);
    fflush(stdout);
  }
  return 0;
}
