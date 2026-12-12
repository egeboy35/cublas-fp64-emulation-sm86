// One step per process (the driver applies a timeout, so a hang is reported instead of blocking):
//   atomic_small2 <type 0..4> <kind 0..3> <step 0..6>    host
//   atomic_small2 dev <type> <kind>                       device, non-CAS steps only (2,3,4,6) + raw storage
// kinds: 0 cuda::std::atomic, 1 cuda::atomic<device>, 2 cuda::std::atomic_ref, 3 cuda::atomic_ref<device>
#include <cuda/atomic>
#include <cuda/std/atomic>
#include <cuda/std/limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

template <class A, class T, bool MM> __host__ __device__ int step(A& a, int s, T& out1, T& out2)
{
  using L = cuda::std::numeric_limits<T>;
  T e;
  switch (s)
  {
    case 0: a.store(L::max()); a.fetch_add(T(1)); out1 = a.load(); return out1 == L::min();
    case 1: { a.store(L::max()); a.fetch_add(T(1)); e = a.load(); bool ok = a.compare_exchange_strong(e, T(5)); out1 = a.load(); return ok && out1 == T(5); }
    case 2: if constexpr (MM) { a.store(L::max()); a.fetch_add(T(1)); out1 = a.fetch_max(T(5)); out2 = a.load(); return out1 == L::min() && out2 == T(5); } return -1;
    case 3: if constexpr (MM) { a.store(L::max()); a.fetch_add(T(1)); out1 = a.fetch_min(T(5)); out2 = a.load(); return out1 == L::min() && out2 == L::min(); } return -1;
    case 4: if constexpr (MM) { a.store(L::min()); a.fetch_sub(T(1)); out1 = a.fetch_max(T(5)); out2 = a.load(); return out1 == L::max() && out2 == L::max(); } return -1;
    case 5: { a.store(L::max()); a.fetch_add(T(1)); e = a.load(); bool ok = a.compare_exchange_weak(e, T(e + 1)); if (!ok) ok = a.compare_exchange_weak(e, T(e + 1)); out1 = a.load(); return ok && out1 == T(L::min() + 1); }
    default: { a.store(T(100)); a.fetch_add(T(100)); e = a.load(); bool ok = a.compare_exchange_strong(e, T(1)); out1 = a.load(); return ok && out1 == T(1); }
  }
}

template <class T> __host__ __device__ int run(int kind, int s, T& o1, T& o2, uint32_t& raw)
{
  alignas(4) T arr[4] = {T(0x11), T(0), T(0x22), T(0x33)};
  int r;
  switch (kind)
  {
    case 0: { cuda::std::atomic<T> a{T(0)}; r = step<decltype(a), T, false>(a, s, o1, o2); a.store(cuda::std::numeric_limits<T>::max()); a.fetch_add(T(1)); memcpy(&raw, &a, sizeof(a) < 4 ? sizeof(a) : 4); return r; }
    case 1: { cuda::atomic<T, cuda::thread_scope_device> a{T(0)}; r = step<decltype(a), T, true>(a, s, o1, o2); a.store(cuda::std::numeric_limits<T>::max()); a.fetch_add(T(1)); memcpy(&raw, &a, sizeof(a) < 4 ? sizeof(a) : 4); return r; }
    case 2: { cuda::std::atomic_ref<T> a(arr[1]); return step<decltype(a), T, false>(a, s, o1, o2); }
    default: { cuda::atomic_ref<T, cuda::thread_scope_device> a(arr[1]); return step<decltype(a), T, true>(a, s, o1, o2); }
  }
}

template <class T> __global__ void k(int kind, int* res, long long* o)
{
  const int steps[4] = {2, 3, 4, 0};
  for (int i = 0; i < 4; ++i) { T a = 0, b = 0; uint32_t raw = 0; res[i] = run<T>(kind, steps[i], a, b, raw); o[3 * i] = a; o[3 * i + 1] = b; o[3 * i + 2] = raw; }
}

template <class T> int host(int kind, int s)
{
  T a = 0, b = 0; uint32_t raw = 0;
  int r = run<T>(kind, s, a, b, raw);
  printf("%s out=%lld,%lld raw_storage_after_max+1=0x%08x sizeof=%zu\n", r < 0 ? "n/a" : r ? "ok" : "WRONG", (long long) a, (long long) b, raw,
         kind == 0 ? sizeof(cuda::std::atomic<T>) : sizeof(cuda::atomic<T, cuda::thread_scope_device>));
  return 0;
}
template <class T> int dev(int kind)
{
  int* r; long long* o; cudaMallocManaged(&r, 4 * sizeof(int)); cudaMallocManaged(&o, 12 * sizeof(long long));
  k<T><<<1, 1>>>(kind, r, o); cudaDeviceSynchronize();
  const int steps[4] = {2, 3, 4, 0};
  for (int i = 0; i < 4; ++i) printf("step%d:%s(%lld,%lld) ", steps[i], r[i] < 0 ? "n/a" : r[i] ? "ok" : "WRONG", o[3 * i], o[3 * i + 1]);
  printf("raw=0x%08llx\n", (unsigned long long) o[11]);
  return 0;
}

int main(int argc, char** argv)
{
  const bool d = argc > 1 && !strcmp(argv[1], "dev");
  const int t = atoi(argv[d ? 2 : 1]), kind = atoi(argv[d ? 3 : 2]), s = d ? 0 : atoi(argv[3]);
  switch (t)
  {
    case 0: return d ? dev<int8_t>(kind) : host<int8_t>(kind, s);
    case 1: return d ? dev<uint8_t>(kind) : host<uint8_t>(kind, s);
    case 2: return d ? dev<int16_t>(kind) : host<int16_t>(kind, s);
    case 3: return d ? dev<uint16_t>(kind) : host<uint16_t>(kind, s);
    default: return d ? dev<char>(kind) : host<char>(kind, s);
  }
}
