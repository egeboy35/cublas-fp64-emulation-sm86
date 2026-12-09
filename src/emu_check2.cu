// T1b v2: one cuBLAS handle per configuration (no state leakage between configs)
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
static int n; static double *dA, *dB, *dC; static const double one = 1.0, zero = 0.0;
static void gemm(cublasHandle_t h){ CB(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dB, n, &zero, dC, n)); }
static cublasHandle_t mk(int emu, int bits, void* ws, size_t wsz){
  cublasHandle_t h; CB(cublasCreate(&h)); CB(cublasSetWorkspace(h, ws, wsz));
  if (!emu) return h;
  CB(cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
  CB(cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER));
  if (bits > 0) { CB(cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED));
                  CB(cublasSetFixedPointEmulationMaxMantissaBitCount(h, bits)); }
  return h;
}
static float timed(cublasHandle_t h){
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a)); gemm(h); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  float ms; CK(cudaEventElapsedTime(&ms, a, b)); cudaEventDestroy(a); cudaEventDestroy(b); return ms;
}
static float med(std::vector<float> v){ std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main(int argc, char** argv){
  n = argc > 1 ? atoi(argv[1]) : 2048; int R = argc > 2 ? atoi(argv[2]) : 10;
  size_t N = (size_t)n * n; std::mt19937_64 g(7); std::uniform_real_distribution<double> u(-1, 1);
  std::vector<double> hA(N), hB(N), h1(N);
  for (auto& x : hA) x = u(g); for (auto& x : hB) x = u(g);
  CK(cudaMalloc(&dA, N * 8)); CK(cudaMalloc(&dB, N * 8)); CK(cudaMalloc(&dC, N * 8));
  CK(cudaMemcpy(dA, hA.data(), N * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, hB.data(), N * 8, cudaMemcpyHostToDevice));
  void* ws; size_t wsz = (size_t)1 << 30; CK(cudaMalloc(&ws, wsz));
  cublasHandle_t hn = mk(0, 0, ws, wsz), hd = mk(1, 0, ws, wsz), hf = mk(1, 55, ws, wsz);
  gemm(hn); gemm(hd); gemm(hf); CK(cudaDeviceSynchronize());
  std::vector<float> tn, td, tf, rd, rf;
  for (int r = 0; r < R; r++) { float a = timed(hn), b = timed(hd), c = timed(hf);
    tn.push_back(a); td.push_back(b); tf.push_back(c); rd.push_back(a / b); rf.push_back(a / c); }
  printf("interleaved,n=%d,rounds=%d,native_ms=%.3f,emu_dyn_ms=%.3f,emu_fix55_ms=%.3f,speedup_dyn_median=%.2f,speedup_dyn_min=%.2f,speedup_fix55_median=%.2f,speedup_fix55_min=%.2f\n",
    n, R, med(tn), med(td), med(tf), med(rd), *std::min_element(rd.begin(), rd.end()), med(rf), *std::min_element(rf.begin(), rf.end()));
  // special values with fresh handles
  std::vector<double> hS = hA; hS[0] = INFINITY; hS[1] = NAN;
  CK(cudaMemcpy(dA, hS.data(), N * 8, cudaMemcpyHostToDevice));
  auto chk = [&](cublasHandle_t h, const char* tag){
    float ms = timed(h); CK(cudaMemcpy(h1.data(), dC, N * 8, cudaMemcpyDeviceToHost));
    size_t r0 = 0, r1 = 0, other = 0, inf0 = 0, nan1 = 0;
    for (size_t j = 0; j < (size_t)n; j++) for (size_t i = 0; i < (size_t)n; i++) { double v = h1[j * n + i]; bool nf = !std::isfinite(v);
      if (i == 0 && nf) { r0++; if (std::isinf(v)) inf0++; } else if (i == 1 && nf) { r1++; if (std::isnan(v)) nan1++; } else if (nf) other++; }
    printf("special,%s,ms=%.3f,row0_nonfinite=%zu(inf=%zu),row1_nonfinite=%zu(nan=%zu),other_nonfinite=%zu,expected_row=%d\n", tag, ms, r0, inf0, r1, nan1, other, n);
  };
  chk(hn, "native"); chk(hd, "emu_dyn_defaultmask"); chk(hf, "emu_fix55_defaultmask");
  CB(cublasSetEmulationSpecialValuesSupport(hd, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE));
  CB(cublasSetEmulationSpecialValuesSupport(hf, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE));
  chk(hd, "emu_dyn_masknone"); chk(hf, "emu_fix55_masknone");
  // cost of special-value support on finite data (fix55 handle, interleaved)
  CK(cudaMemcpy(dA, hA.data(), N * 8, cudaMemcpyHostToDevice));
  cublasHandle_t hf2 = mk(1, 55, ws, wsz); gemm(hf2);
  std::vector<float> tdef, tnone;
  for (int r = 0; r < R; r++) { tdef.push_back(timed(hf2)); tnone.push_back(timed(hf)); }
  printf("special_cost,n=%d,fix55_defaultmask_ms=%.3f,fix55_masknone_ms=%.3f\n", n, med(tdef), med(tnone));
  return 0;
}
