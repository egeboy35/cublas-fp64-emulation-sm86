// cuBLASLt matmul epilogue fusion correctness: C = act(alpha*A*B + beta*C0 + bias). Compare the fused Lt result
// against a manual reference (plain cublasSgemm, then bias and activation on the host). Epilogues tested:
// DEFAULT (no bias/act), BIAS, RELU_BIAS, GELU_BIAS. FP32. If the fused result diverges from the reference
// beyond tolerance, that is a high-value correctness bug in the fused path.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937_64 rng(21);
static float U() { return std::uniform_real_distribution<float>(-1, 1)(rng); }
static float* up(const std::vector<float>& h){ float* d; cudaMalloc(&d,h.size()*4); cudaMemcpy(d,h.data(),h.size()*4,cudaMemcpyHostToDevice); return d; }

static float gelu(float x){ // tanh approximation of GELU (what fused kernels typically use)
  float x3 = x*x*x; return 0.5f * x * (1.0f + tanhf(0.7978845608028654f*(x + 0.044715f*x3))); }

static int tests=0, flagged=0;

static void test(cublasLtHandle_t lt, int m, int n, int kk, cublasLtEpilogue_t epi, const char* name)
{
  std::vector<float> A((size_t)m*kk), B((size_t)kk*n), bias(m);
  for(auto& x:A) x=U(); for(auto& x:B) x=U(); for(auto& x:bias) x=U();
  float *dA=up(A), *dB=up(B), *dC, *dbias=up(bias);
  cudaMalloc(&dC,4*(size_t)m*n);
  float alpha=1.0f, beta=0.0f;
  cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t N=CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &N, sizeof(N));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &N, sizeof(N));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
  if(epi!=CUBLASLT_EPILOGUE_DEFAULT)
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dbias, sizeof(dbias));
  cublasLtMatrixLayout_t la,lb,lc;
  cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, m, kk, m);
  cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, kk, n, kk);
  cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, m, n, m);
  void* ws; size_t wss=1<<24; cudaMalloc(&ws,wss);
  cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wss, sizeof(wss));
  cublasLtMatmulHeuristicResult_t heur{}; int got=0;
  cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &heur, &got);
  if(got==0){ printf("  %-10s m=%d n=%d k=%d: no algo\n",name,m,n,kk); return; }
  cublasStatus_t st=cublasLtMatmul(lt, op, &alpha, dA, la, dB, lb, &beta, dC, lc, dC, lc, &heur.algo, ws, wss, 0);
  cudaDeviceSynchronize();
  std::vector<float> C((size_t)m*n); cudaMemcpy(C.data(),dC,4*(size_t)m*n,cudaMemcpyDeviceToHost);
  // reference: C_ref[i,j] = act( sum_p A[i,p]B[p,j] + bias[i] )
  double worst=0;
  for(int j=0;j<n;++j) for(int i=0;i<m;++i){
    double acc=0; for(int p=0;p<kk;++p) acc += (double)A[i+(size_t)p*m]*B[p+(size_t)j*kk];
    if(epi!=CUBLASLT_EPILOGUE_DEFAULT) acc += bias[i];
    if(epi==CUBLASLT_EPILOGUE_RELU_BIAS) acc = acc>0?acc:0;
    if(epi==CUBLASLT_EPILOGUE_GELU_BIAS) acc = gelu((float)acc);
    double rel = std::fabs(C[i+(size_t)j*m]-acc)/(std::fabs(acc)+1.0);
    if(std::isnan(C[i+(size_t)j*m])) rel=1e30;
    if(rel>worst) worst=rel;
  }
  ++tests;
  double tol = (epi==CUBLASLT_EPILOGUE_GELU_BIAS)?2e-4:1e-5; // gelu uses a tanh/poly approx in some paths
  if(st!=0 || worst>tol){ ++flagged; printf("  FLAG %-10s m=%d n=%d k=%d st=%d worstrel=%.3g\n",name,m,n,kk,(int)st,worst); }
  cublasLtMatmulDescDestroy(op); cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
  cublasLtMatmulPreferenceDestroy(pref);
  cudaFree(dA);cudaFree(dB);cudaFree(dC);cudaFree(dbias);cudaFree(ws);
}

int main(){
  cublasLtHandle_t lt; cublasLtCreate(&lt);
  size_t v=cublasLtGetVersion(); printf("cuBLASLt %zu  (epilogue fusion vs reference)\n",v);
  int shapes[][3]={{64,64,64},{128,256,512},{256,128,64},{33,65,129},{512,512,512},{1,128,256},{1024,8,1024}};
  struct E{cublasLtEpilogue_t e; const char* n;} es[]={
    {CUBLASLT_EPILOGUE_DEFAULT,"default"},{CUBLASLT_EPILOGUE_BIAS,"bias"},
    {CUBLASLT_EPILOGUE_RELU_BIAS,"relu_bias"},{CUBLASLT_EPILOGUE_GELU_BIAS,"gelu_bias"}};
  for(auto& s:shapes) for(auto& e:es) test(lt,s[0],s[1],s[2],e.e,e.n);
  printf("cuda: %s\ntests %d flagged %d\n",cudaGetErrorString(cudaDeviceSynchronize()),tests,flagged);
  return 0;
}
