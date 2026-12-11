// E15: cuStreamBeginRecaptureToGraph (CUDA 13.5) vs its header documentation (cuda.h):
//  - node creation order must be identical; recapture fails immediately for topology mismatches
//  - other parameter mismatches call the callback; a non-success return fails the recapture immediately
//  - user objects of the graph are released before the recapture
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void setk(int* p, int v) { *p = v; }
__global__ void addk(int* p, int v) { *p += v; }

struct Log { int calls = 0; int status[16]; int type[16]; bool fail = false; };
static CUresult CUDA_CB cb(void* data, CUgraphNode, const CUgraphNodeParams* o, const CUgraphNodeParams*, CUgraphRecaptureStatus st)
{
  Log* L = (Log*)data;
  if (L->calls < 16) { L->status[L->calls] = (int)st; L->type[L->calls] = o ? (int)o->type : -1; }
  L->calls++;
  return L->fail ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
}

static int* d;  // d[0], d[1] used by the graph, d[4..] scratch
enum Var { SAME_SHAPE, EXTRA_NODE, FEWER_NODES, SWAPPED, BIGGER_MEMCPY };

// Returns the first error seen while enqueueing.
static cudaError_t body(cudaStream_t s, Var v, int v1, int v2)
{
  cudaError_t first = cudaSuccess;
  auto keep = [&](cudaError_t e) { if (e && !first) first = e; };
  if (v == SWAPPED) { addk<<<1, 1, 0, s>>>(d + 1, v2); keep(cudaGetLastError()); }
  setk<<<1, 1, 0, s>>>(d, v1); keep(cudaGetLastError());
  if (v == FEWER_NODES) return first;
  keep(cudaMemcpyAsync(d + 1, d, v == BIGGER_MEMCPY ? 8 : 4, cudaMemcpyDeviceToDevice, s));
  if (v != SWAPPED) { addk<<<1, 1, 0, s>>>(d + 1, v2); keep(cudaGetLastError()); }
  if (v == EXTRA_NODE) { addk<<<1, 1, 0, s>>>(d + 1, 1000); keep(cudaGetLastError()); }
  return first;
}

static int run_and_read(cudaGraph_t g, cudaStream_t s)
{
  cudaGraphExec_t e; if (cudaGraphInstantiate(&e, g, 0)) return -999;
  cudaMemset(d, 0, 16); cudaGraphLaunch(e, s); cudaStreamSynchronize(s);
  int v[2]; cudaMemcpy(v, d, 8, cudaMemcpyDeviceToHost); cudaGraphExecDestroy(e); return v[1];
}

static int destroyed = 0;
static void CUDART_CB on_destroy(void*) { destroyed++; }

static void test(const char* name, Var v, int v1, int v2, bool cb_fails, int expect_value_if_ok)
{
  cudaStream_t s; cudaStreamCreate(&s);
  cudaGraph_t g; cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); body(s, SAME_SHAPE, 1, 10); cudaStreamEndCapture(s, &g);
  size_t n0 = 0; cudaGraphGetNodes(g, nullptr, &n0); std::vector<cudaGraphNode_t> nodes0(n0); cudaGraphGetNodes(g, nodes0.data(), &n0);
  cudaUserObject_t uo; cudaUserObjectCreate(&uo, nullptr, on_destroy, 1, cudaUserObjectNoDestructorSync);
  cudaGraphRetainUserObject(g, uo, 1, cudaGraphUserObjectMove);
  int destroyed_before = destroyed;
  cudaGraphExec_t ex; cudaGraphInstantiate(&ex, g, 0);

  Log L; L.fail = cb_fails;
  CUresult rb = cuStreamBeginRecaptureToGraph((CUstream)s, CU_STREAM_CAPTURE_MODE_GLOBAL, (CUgraph)g, cb, &L);
  cudaError_t eb = body(s, v, v1, v2);
  cudaStreamCaptureStatus mid; cudaError_t emid = cudaStreamIsCapturing(s, &mid);
  printf("\n  [before EndCapture] cudaStreamIsCapturing %s, status %d (0 none, 1 active, 2 invalidated)", cudaGetErrorName(emid), (int)mid);
  cudaGraph_t gout = nullptr; cudaError_t ee = cudaStreamEndCapture(s, &gout);
  if (gout) { size_t ng = 0; cudaGraphGetNodes(gout, nullptr, &ng);
              printf("\n  [EndCapture output] graph %s, %zu nodes", gout == g ? "== original" : "!= original", ng); }
  cudaGetLastError();
  cudaStreamCaptureStatus cs; cudaStreamIsCapturing(s, &cs);
  printf("\n[%s]\n  begin %d, enqueue %s, end %s, still capturing %s, callbacks %d", name, (int)rb, cudaGetErrorName(eb),
         cudaGetErrorName(ee), cs == cudaStreamCaptureStatusNone ? "no" : "YES", L.calls);
  for (int i = 0; i < L.calls && i < 16; i++) printf(" (node type %d, status %d)", L.type[i], L.status[i]);
  printf("\n  user object released before recapture: %s\n", destroyed > destroyed_before ? "yes" : "no");
  if (!eb && !ee && !rb) {
    size_t n1 = 0; cudaGraphGetNodes(g, nullptr, &n1); std::vector<cudaGraphNode_t> nodes1(n1); cudaGraphGetNodes(g, nodes1.data(), &n1);
    bool same_handles = (n1 == n0) && memcmp(nodes0.data(), nodes1.data(), n0 * sizeof(cudaGraphNode_t)) == 0;
    int fresh = run_and_read(g, s);
    cudaGraphExecUpdateResultInfo info{}; cudaError_t eu = cudaGraphExecUpdate(ex, g, &info);
    cudaMemset(d, 0, 16); cudaGraphLaunch(ex, s); cudaStreamSynchronize(s); int vu; cudaMemcpy(&vu, d + 1, 4, cudaMemcpyDeviceToHost);
    printf("  returned graph is the same object: %s, nodes %zu -> %zu, same node handles: %s\n", gout == g ? "yes" : "NO", n0, n1, same_handles ? "yes" : "no");
    printf("  value from a fresh instantiation %d (expected %d), exec update %s -> value %d\n", fresh, expect_value_if_ok, cudaGetErrorName(eu), vu);
  }
  cudaGraph_t gt; cudaError_t e1 = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); body(s, SAME_SHAPE, 3, 4);
  cudaError_t e2 = cudaStreamEndCapture(s, &gt);
  printf("  stream usable for a normal capture afterwards: %s / %s\n", cudaGetErrorName(e1), cudaGetErrorName(e2));
  cudaGetLastError();
}

// User objects: no executable graph holds a reference here, so releasing them must run the destructor.
static void user_object_test()
{
  cudaStream_t s; cudaStreamCreate(&s);
  cudaGraph_t g; cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); body(s, SAME_SHAPE, 1, 10); cudaStreamEndCapture(s, &g);
  cudaUserObject_t uo;
  cudaError_t ec = cudaUserObjectCreate(&uo, nullptr, on_destroy, 1, cudaUserObjectNoDestructorSync);
  cudaError_t er = cudaGraphRetainUserObject(g, uo, 1, cudaGraphUserObjectMove);
  int before = destroyed;
  auto wait = [&] { for (int i = 0; i < 100 && destroyed == before; i++) { cudaDeviceSynchronize(); usleep(10000); } };
  Log L;
  cuStreamBeginRecaptureToGraph((CUstream)s, CU_STREAM_CAPTURE_MODE_GLOBAL, (CUgraph)g, cb, &L);
  wait();
  int during = destroyed - before;
  body(s, SAME_SHAPE, 1, 10);
  cudaGraph_t gout; cudaError_t ee = cudaStreamEndCapture(s, &gout); wait();
  printf("\n[user object owned only by the graph]\n  create %s, retain %s, destructor ran after begin-recapture: %s, after end: %s\n",
         cudaGetErrorName(ec), cudaGetErrorName(er), during ? "yes" : "no", destroyed > before ? "yes" : "no");
  cudaGraphDestroy(g); wait();
  printf("  end %s, destructor ran after cudaGraphDestroy: %s\n", cudaGetErrorName(ee), destroyed > before ? "yes" : "no");
}

// Baseline: what plain stream capture does when an enqueued operation fails because of the capture.
static void baseline_invalidation()
{
  cudaStream_t s; cudaStreamCreate(&s);
  cudaGraph_t g = nullptr;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  setk<<<1, 1, 0, s>>>(d, 1);
  cudaError_t bad = cudaStreamSynchronize(s);   // not allowed while capturing
  cudaStreamCaptureStatus st; cudaStreamIsCapturing(s, &st);
  cudaError_t ee = cudaStreamEndCapture(s, &g);
  printf("\n[baseline: plain capture, cudaStreamSynchronize inside capture]\n  sync %s, status before end %d, end %s, graph %s\n",
         cudaGetErrorName(bad), (int)st, cudaGetErrorName(ee), g ? "non-null" : "null");
  cudaGetLastError();
}

// Extra trailing kernel: is the extra work silently dropped?
static void extra_kernel_value_test()
{
  cudaStream_t s; cudaStreamCreate(&s);
  cudaGraph_t g; cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); body(s, SAME_SHAPE, 1, 10); cudaStreamEndCapture(s, &g);
  Log L;
  cuStreamBeginRecaptureToGraph((CUstream)s, CU_STREAM_CAPTURE_MODE_GLOBAL, (CUgraph)g, cb, &L);
  setk<<<1, 1, 0, s>>>(d, 1);
  cudaMemcpyAsync(d + 1, d, 4, cudaMemcpyDeviceToDevice, s);
  addk<<<1, 1, 0, s>>>(d + 1, 10);
  addk<<<1, 1, 0, s>>>(d + 1, 1000);      // extra node
  cudaGraph_t gout = nullptr; cudaError_t ee = cudaStreamEndCapture(s, &gout);
  cudaError_t last = cudaGetLastError();
  int v = gout ? run_and_read(gout, s) : -1;
  printf("\n[recapture with one extra kernel, checking only cudaStreamEndCapture like typical code]\n"
         "  end %s, cudaGetLastError %s, graph runs and gives %d (the recaptured sequence would give 1011)\n",
         cudaGetErrorName(ee), cudaGetErrorName(last), v);
}

// Extra trailing node enqueued with a call that returns its error directly (memcpy) instead of a kernel launch.
static void extra_memcpy_test()
{
  cudaStream_t s; cudaStreamCreate(&s);
  cudaGraph_t g; cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); body(s, SAME_SHAPE, 1, 10); cudaStreamEndCapture(s, &g);
  Log L;
  cuStreamBeginRecaptureToGraph((CUstream)s, CU_STREAM_CAPTURE_MODE_GLOBAL, (CUgraph)g, cb, &L);
  body(s, SAME_SHAPE, 1, 10);
  cudaError_t em = cudaMemcpyAsync(d + 4, d, 4, cudaMemcpyDeviceToDevice, s);
  cudaGraph_t gout = nullptr; cudaError_t ee = cudaStreamEndCapture(s, &gout);
  size_t ng = 0; if (gout) cudaGraphGetNodes(gout, nullptr, &ng);
  printf("\n[one extra memcpy node at the end]\n  extra memcpy %s, end %s, output graph %s with %zu nodes\n", cudaGetErrorName(em),
         cudaGetErrorName(ee), gout ? (gout == g ? "== original" : "!= original") : "null", ng);
  cudaGetLastError();
}

int main()
{
  int drv; cudaDriverGetVersion(&drv); printf("# driver %d\n", drv);
  cudaMalloc(&d, 64);
  user_object_test();
  baseline_invalidation();
  extra_kernel_value_test();
  extra_memcpy_test();
  test("same shape, new kernel arguments", SAME_SHAPE, 2, 20, false, 22);
  test("same shape, same arguments", SAME_SHAPE, 1, 10, false, 11);
  test("one extra kernel node (topology mismatch)", EXTRA_NODE, 1, 10, false, -1);
  test("last two nodes missing (topology mismatch)", FEWER_NODES, 1, 10, false, -1);
  test("kernel order swapped", SWAPPED, 1, 10, false, -1);
  test("callback returns an error", SAME_SHAPE, 2, 20, true, -1);
  test("memcpy size changed 4 -> 8 bytes", BIGGER_MEMCPY, 2, 20, false, 22);
  return 0;
}
