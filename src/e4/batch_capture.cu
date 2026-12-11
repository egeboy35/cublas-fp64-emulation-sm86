// E4: cudaMemcpyBatchAsync under stream capture, and batched vs per-copy cost, plain and inside graphs.
// Build once with CUDA 13.3 and once with CUDA 13.5 (cudart is linked statically); run on the same R620 driver.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t _e=(x); if(_e!=cudaSuccess){printf("CUDA_ERR %s line %d: %s\n",#x,__LINE__,cudaGetErrorString(_e)); exit(1);} }while(0)
static float med(std::vector<float> v){ std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(){
  int drv = 0, rt = 0; CK(cudaDriverGetVersion(&drv)); CK(cudaRuntimeGetVersion(&rt));
  printf("# driver_api=%d runtime=%d\n", drv, rt);
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  const size_t MAXB = (size_t)256 << 20;
  char* hsrc; CK(cudaMallocHost(&hsrc, MAXB));
  for (size_t i = 0; i < MAXB; i++) hsrc[i] = (char)(i * 131 + 7);
  char *dsrc, *ddst; CK(cudaMalloc(&dsrc, MAXB)); CK(cudaMalloc(&ddst, MAXB));
  CK(cudaMemcpy(dsrc, hsrc, MAXB, cudaMemcpyHostToDevice));
  cudaMemcpyAttributes attr; memset(&attr, 0, sizeof(attr)); attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  size_t attrIdx = 0;

  // 1) capture probe
  {
    const int N = 8; const size_t sz = 4096;
    std::vector<void*> d(N); std::vector<const void*> sp(N); std::vector<size_t> szs(N, sz);
    for (int i = 0; i < N; i++) { d[i] = ddst + i * sz; sp[i] = dsrc + i * sz; }
    CK(cudaMemset(ddst, 0, N * sz));
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    cudaError_t e1 = cudaMemcpyBatchAsync(d.data(), sp.data(), szs.data(), N, &attr, &attrIdx, 1, s);
    cudaGraph_t gph = nullptr; cudaError_t e2 = cudaStreamEndCapture(s, &gph);
    printf("capture_probe,batch_call=%s,end_capture=%s", cudaGetErrorName(e1), cudaGetErrorName(e2));
    if (e1 == cudaSuccess && e2 == cudaSuccess && gph) {
      size_t nn = 0; CK(cudaGraphGetNodes(gph, nullptr, &nn)); std::vector<cudaGraphNode_t> nodes(nn);
      CK(cudaGraphGetNodes(gph, nodes.data(), &nn));
      printf(",nodes=%zu,types=", nn);
      for (auto nd : nodes) { cudaGraphNodeType t = (cudaGraphNodeType)-1; cudaError_t et = cudaGraphNodeGetType(nd, &t);
        printf("%d(%s);", (int)t, cudaGetErrorName(et)); cudaGetLastError(); }
      cudaGraphExec_t ex = nullptr; cudaError_t ei = cudaGraphInstantiate(&ex, gph, 0); printf(",instantiate=%s", cudaGetErrorName(ei));
      if (ei == cudaSuccess) {
        cudaError_t el = cudaGraphLaunch(ex, s); cudaError_t es = cudaStreamSynchronize(s);
        printf(",launch=%s,sync=%s", cudaGetErrorName(el), cudaGetErrorName(es));
        std::vector<char> back(N * sz); CK(cudaMemcpy(back.data(), ddst, N * sz, cudaMemcpyDeviceToHost));
        printf(",data_ok=%d", memcmp(back.data(), hsrc, N * sz) == 0);
        cudaGraphExecDestroy(ex);
      }
      cudaGraphDestroy(gph); cudaGetLastError();
    }
    printf("\n"); cudaGetLastError();
  }

  // 2) performance: loop of cudaMemcpyAsync vs one cudaMemcpyBatchAsync, plain and as a captured graph
  printf("kind,N,size_B,variant,host_enqueue_us,gpu_ms\n");
  const int R = 20;
  for (int kind = 0; kind < 2; kind++) {
    const char* src = kind == 0 ? hsrc : dsrc; const char* kname = kind == 0 ? "H2D" : "D2D";
    for (int N : {16, 256, 4096}) for (size_t sz : {(size_t)256, (size_t)4096, (size_t)65536, (size_t)1048576}) {
      if ((size_t)N * sz > MAXB) continue;
      std::vector<void*> d(N); std::vector<const void*> sp(N); std::vector<size_t> szs(N, sz);
      for (int i = 0; i < N; i++) { d[i] = ddst + i * sz; sp[i] = src + i * sz; }
      auto loop = [&](){ for (int i = 0; i < N; i++) CK(cudaMemcpyAsync(d[i], sp[i], sz, cudaMemcpyDefault, s)); };
      auto batch = [&](){ CK(cudaMemcpyBatchAsync(d.data(), sp.data(), szs.data(), N, &attr, &attrIdx, 1, s)); };
      cudaGraphExec_t gl = nullptr, gb = nullptr;
      { cudaGraph_t g; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal)); loop(); CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&gl, g, 0)); cudaGraphDestroy(g); }
      { cudaGraph_t g = nullptr; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        cudaError_t e = cudaMemcpyBatchAsync(d.data(), sp.data(), szs.data(), N, &attr, &attrIdx, 1, s);
        cudaError_t e2 = cudaStreamEndCapture(s, &g);
        if (e == cudaSuccess && e2 == cudaSuccess) CK(cudaGraphInstantiate(&gb, g, 0));
        if (g) cudaGraphDestroy(g); cudaGetLastError(); }
      for (int v = 0; v < 4; v++) {
        if (v == 3 && !gb) continue;
        auto go = [&](){ if (v == 0) loop(); else if (v == 1) batch(); else if (v == 2) CK(cudaGraphLaunch(gl, s)); else CK(cudaGraphLaunch(gb, s)); };
        go(); go(); CK(cudaStreamSynchronize(s));
        std::vector<float> th(R), tg(R); cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int r = 0; r < R; r++) {
          CK(cudaEventRecord(a, s)); auto t0 = std::chrono::high_resolution_clock::now(); go();
          auto t1 = std::chrono::high_resolution_clock::now(); CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
          th[r] = std::chrono::duration<float, std::micro>(t1 - t0).count(); CK(cudaEventElapsedTime(&tg[r], a, b));
        }
        const char* vn[4] = {"loop_memcpyAsync", "batchAsync", "graph_of_loop", "graph_of_batch"};
        printf("%s,%d,%zu,%s,%.1f,%.4f\n", kname, N, sz, vn[v], med(th), med(tg));
        cudaEventDestroy(a); cudaEventDestroy(b);
      }
      std::vector<char> back(4096); CK(cudaMemcpy(back.data(), ddst + (size_t)(N - 1) * sz, std::min(sz, (size_t)4096), cudaMemcpyDeviceToHost));
      if (memcmp(back.data(), (kind == 0 ? hsrc : hsrc) + (size_t)(N - 1) * sz, std::min(sz, (size_t)4096))) printf("# DATA MISMATCH %s N=%d sz=%zu\n", kname, N, sz);
      cudaGraphExecDestroy(gl); if (gb) cudaGraphExecDestroy(gb);
    }
  }
  return 0;
}
