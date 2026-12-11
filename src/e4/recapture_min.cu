// Minimal reproducer: cuStreamBeginRecaptureToGraph (CUDA 13.5) with one extra trailing node.
// The extra enqueue fails with cudaErrorGraphRecaptureFailure, but the capture is not invalidated and
// cudaStreamEndCapture returns cudaSuccess with the old graph, so the extra work is silently dropped.
// Build: nvcc -arch=sm_86 recapture_min.cu -lcuda
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void add(int* p, int v) { *p += v; }

static CUresult CUDA_CB on_mismatch(void*, CUgraphNode, const CUgraphNodeParams*, const CUgraphNodeParams*, CUgraphRecaptureStatus)
{
  return CUDA_SUCCESS;
}

static int run(cudaGraph_t g, cudaStream_t s, int* d)
{
  cudaGraphExec_t e; cudaGraphInstantiate(&e, g, 0);
  cudaMemset(d, 0, 4); cudaGraphLaunch(e, s); cudaStreamSynchronize(s);
  int v; cudaMemcpy(&v, d, 4, cudaMemcpyDeviceToHost); cudaGraphExecDestroy(e); return v;
}

int main()
{
  int* d; cudaMalloc(&d, 4);
  cudaStream_t s; cudaStreamCreate(&s);

  // Original graph: two kernels
  cudaGraph_t g;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  add<<<1, 1, 0, s>>>(d, 1);
  add<<<1, 1, 0, s>>>(d, 10);
  cudaStreamEndCapture(s, &g);
  printf("original graph result: %d\n", run(g, s, d));                     // 11

  // Recapture into the same graph with one extra kernel at the end
  CUresult rb = cuStreamBeginRecaptureToGraph((CUstream)s, CU_STREAM_CAPTURE_MODE_GLOBAL, (CUgraph)g, on_mismatch, nullptr);
  add<<<1, 1, 0, s>>>(d, 1);
  add<<<1, 1, 0, s>>>(d, 10);
  add<<<1, 1, 0, s>>>(d, 1000);                                              // topology mismatch
  cudaError_t launch_err = cudaGetLastError();
  cudaStreamCaptureStatus st; cudaStreamIsCapturing(s, &st);
  cudaGraph_t out = nullptr;
  cudaError_t end_err = cudaStreamEndCapture(s, &out);
  printf("begin recapture: %d\n", (int)rb);
  printf("extra launch:    %s\n", cudaGetErrorName(launch_err));               // cudaErrorGraphRecaptureFailure
  printf("capture status before EndCapture: %d (1 = active, 2 = invalidated)\n", (int)st);   // 1
  printf("EndCapture:      %s, graph %s\n", cudaGetErrorName(end_err), out == g ? "== original" : "other");  // cudaSuccess
  if (out) printf("graph result:    %d (the recaptured sequence would give 1011)\n", run(out, s, d)); // 11

  // For comparison: plain capture is invalidated when an enqueue fails because of the capture
  cudaGraph_t g2 = nullptr;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  add<<<1, 1, 0, s>>>(d, 1);
  cudaError_t bad = cudaStreamSynchronize(s);
  cudaStreamIsCapturing(s, &st);
  end_err = cudaStreamEndCapture(s, &g2);
  printf("plain capture: %s, status %d, EndCapture %s\n", cudaGetErrorName(bad), (int)st, cudaGetErrorName(end_err));
  return 0;
}
