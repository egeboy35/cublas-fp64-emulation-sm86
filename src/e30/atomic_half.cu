// cuda::atomic_ref<__half / __nv_bfloat16>: fetch_add, fetch_sub, fetch_min, fetch_max, exchange, compare_exchange on
// global and shared memory (device) and on the host, against float arithmetic rounded to the 16-bit type.
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cmath>

template <class H> __host__ __device__ H f2h(float f);
template <> __host__ __device__ __half f2h<__half>(float f) { return __float2half_rn(f); }
template <> __host__ __device__ __nv_bfloat16 f2h<__nv_bfloat16>(float f) { return __float2bfloat16_rn(f); }
template <class H> __host__ __device__ float h2f(H h) { return (float) h; }

struct Res { float old_v, new_v; };

// op: 0 add, 1 sub, 2 min, 3 max, 4 exchange, 5 cas(expected = a)
template <class H>
__host__ __device__ Res apply(int op, H* p, H b)
{
  cuda::atomic_ref<H, cuda::thread_scope_device> r(*p);
  H old;
  switch (op)
  {
    case 0: old = r.fetch_add(b); break;
    case 1: old = r.fetch_sub(b); break;
    case 2: old = r.fetch_min(b); break;
    case 3: old = r.fetch_max(b); break;
    case 4: old = r.exchange(b); break;
    default: { H e = *p; r.compare_exchange_strong(e, b); old = e; } break;
  }
  return {h2f(old), h2f(*p)};
}

template <class H>
__global__ void kern(int op, const float* a, const float* b, Res* g, Res* s, int n)
{
  __shared__ H sh[1];
  for (int i = 0; i < n; ++i)
  {
    H x = f2h<H>(a[i]);
    g[i] = apply<H>(op, &x, f2h<H>(b[i]));
    sh[0] = f2h<H>(a[i]);
    s[i] = apply<H>(op, &sh[0], f2h<H>(b[i]));
  }
}

template <class H>
float expect(int op, float a, float b)
{
  switch (op)
  {
    case 0: return h2f(f2h<H>(a + b));
    case 1: return h2f(f2h<H>(a - b));
    case 2: return std::fmin(a, b); // fetch_min of extended fp follows fmin? (see report)
    case 3: return std::fmax(a, b);
    default: return b;
  }
}

template <class H>
void run(const char* name)
{
  const float vals[] = {0.f, -0.f, 1.f, -1.f, 2.5f, -2.5f, 65504.f, -65504.f, INFINITY, -INFINITY, NAN, 0.000061f, -3.f};
  const int nv = sizeof(vals) / sizeof(vals[0]), n = nv * nv;
  float *a, *b; Res *g, *s;
  cudaMallocManaged(&a, n * 4); cudaMallocManaged(&b, n * 4); cudaMallocManaged(&g, n * sizeof(Res)); cudaMallocManaged(&s, n * sizeof(Res));
  for (int i = 0; i < nv; ++i) for (int j = 0; j < nv; ++j) { a[i * nv + j] = h2f(f2h<H>(vals[i])); b[i * nv + j] = h2f(f2h<H>(vals[j])); }
  const char* opn[] = {"fetch_add", "fetch_sub", "fetch_min", "fetch_max", "exchange", "cas"};
  for (int op = 0; op < 6; ++op)
  {
    kern<H><<<1, 1>>>(op, a, b, g, s, n);
    cudaDeviceSynchronize();
    int bad = 0;
    for (int i = 0; i < n; ++i)
    {
      H x = f2h<H>(a[i]);
      Res h = apply<H>(op, &x, f2h<H>(b[i]));
      const float want = expect<H>(op, a[i], b[i]);
      auto eq = [](float u, float v) { return (u == v && std::signbit(u) == std::signbit(v)) || (u != u && v != v); };
      auto eqz = [](float u, float v) { return u == v || (u != u && v != v); }; // min/max: either zero sign accepted
      const bool loose = op == 2 || op == 3;
      for (int side = 0; side < 3; ++side)
      {
        const Res& r = side == 0 ? h : side == 1 ? g[i] : s[i];
        const bool ok = (loose ? eqz(r.new_v, want) : eq(r.new_v, want)) && eq(r.old_v, a[i]);
        if (!ok && bad++ < 6)
          printf("  %s %s %s: a=%g b=%g -> old %g new %g, expected new %g\n", name, opn[op],
                 side == 0 ? "host" : side == 1 ? "global" : "shared", a[i], b[i], r.old_v, r.new_v, want);
      }
    }
    printf("%s %-9s: %d mismatches of %d x 3\n", name, opn[op], bad, n);
  }
}

int main()
{
  run<__half>("half");
  run<__nv_bfloat16>("bf16");
  return 0;
}
