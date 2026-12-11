// E13: forward compatibility of a captured cudaMemcpyBatchAsync. Build once with CUDA 13.3 and once with 13.5,
// run both on the same R620 (CUDA 13.5) driver, and call the graph APIs a graph-walking application would use.
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

static void rep(const char* what, cudaError_t e, const char* extra = "")
{
  printf("  %-44s %-28s %s\n", what, cudaGetErrorName(e), extra);
}

static cudaError_t capture(cudaStream_t s, void** dst, void** src, size_t* sizes, int n, cudaGraph_t* g)
{
  cudaMemcpyAttributes attr = {};
  attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
  size_t attrIdx = 0;
  cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  if (e) return e;
  cudaError_t eb = cudaMemcpyBatchAsync((const void**)dst, (const void**)src, sizes, n, &attr, &attrIdx, 1, s);
  e = cudaStreamEndCapture(s, g);
  return eb ? eb : e;
}

int main()
{
  int drv = 0, rt = 0; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
  printf("# driver API %d, runtime %d\n", drv, rt);
  const int n = 4; const size_t bytes = 4096;
  std::vector<std::vector<char>> host(n, std::vector<char>(bytes, 7));
  void *dst[n], *src[n], *dst2[n]; size_t sizes[n];
  char* pinned; cudaMallocHost(&pinned, n * bytes);
  for (int i = 0; i < n; i++) { cudaMalloc(&dst[i], bytes); cudaMalloc(&dst2[i], bytes); src[i] = pinned + i * bytes; sizes[i] = bytes; memset(src[i], i + 1, bytes); }
  cudaStream_t s; cudaStreamCreate(&s);

  cudaGraph_t g; rep("capture cudaMemcpyBatchAsync", capture(s, dst, src, sizes, n, &g));
  size_t cnt = 0; rep("cudaGraphGetNodes (count)", cudaGraphGetNodes(g, nullptr, &cnt));
  std::vector<cudaGraphNode_t> nodes(cnt); cudaGraphGetNodes(g, nodes.data(), &cnt);
  char buf[64]; snprintf(buf, sizeof buf, "nodes=%zu", cnt); printf("  %s\n", buf);
  for (size_t i = 0; i < cnt; i++) {
    cudaGraphNodeType t = (cudaGraphNodeType)-1; cudaError_t e = cudaGraphNodeGetType(nodes[i], &t);
    snprintf(buf, sizeof buf, "type=%d", (int)t); rep("cudaGraphNodeGetType", e, buf);
    alignas(cudaGraphNodeParams) unsigned char pst[sizeof(cudaGraphNodeParams)] = {};
    cudaGraphNodeParams* p = reinterpret_cast<cudaGraphNodeParams*>(pst);
    e = cudaGraphNodeGetParams(nodes[i], p); snprintf(buf, sizeof buf, "params.type=%d", (int)p->type); rep("cudaGraphNodeGetParams", e, buf);
    size_t nd = 0; rep("cudaGraphNodeGetDependentNodes (count)", cudaGraphNodeGetDependentNodes(nodes[i], nullptr, nullptr, &nd));
  }
  cudaGraph_t gc; cudaError_t ec = cudaGraphClone(&gc, g); rep("cudaGraphClone", ec);
  if (!ec) { size_t c2 = 0; cudaGraphGetNodes(gc, nullptr, &c2); std::vector<cudaGraphNode_t> n2(c2); cudaGraphGetNodes(gc, n2.data(), &c2);
             for (auto nd : n2) { cudaGraphNodeType t = (cudaGraphNodeType)-1; rep("  clone: cudaGraphNodeGetType", cudaGraphNodeGetType(nd, &t)); } }
  rep("cudaGraphDebugDotPrint", cudaGraphDebugDotPrint(g, "/tmp/batch_graph.dot", 0));
  cudaGraphExec_t ge; rep("cudaGraphInstantiate", cudaGraphInstantiate(&ge, g, 0));
  rep("cudaGraphLaunch + sync", cudaGraphLaunch(ge, s) ?: cudaStreamSynchronize(s));
  char chk[16]; cudaMemcpy(chk, dst[2], 16, cudaMemcpyDeviceToHost); printf("  data check dst[2][0] = %d (expected 3)\n", chk[0]);
  // same topology, different destinations: whole-graph update
  cudaGraph_t g2; capture(s, dst2, src, sizes, n, &g2);
  cudaGraphExecUpdateResultInfo info; memset(&info, 0, sizeof info);
  cudaError_t eu = cudaGraphExecUpdate(ge, g2, &info); snprintf(buf, sizeof buf, "result=%d", (int)info.result);
  rep("cudaGraphExecUpdate (new destinations)", eu, buf);
  if (!eu) { cudaGraphLaunch(ge, s); cudaStreamSynchronize(s); cudaMemcpy(chk, dst2[1], 16, cudaMemcpyDeviceToHost); printf("  after update dst2[1][0] = %d (expected 2)\n", chk[0]); }
  // embed as a child graph
  cudaGraph_t parent; cudaGraphCreate(&parent, 0); cudaGraphNode_t child;
  rep("cudaGraphAddChildGraphNode", cudaGraphAddChildGraphNode(&child, parent, nullptr, 0, g));
  cudaGraphExec_t pe; rep("instantiate parent", cudaGraphInstantiate(&pe, parent, 0));
  rep("launch parent + sync", cudaGraphLaunch(pe, s) ?: cudaStreamSynchronize(s));
  return 0;
}
