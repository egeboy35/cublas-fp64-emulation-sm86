// cuda::std::atomic / cuda::atomic / atomic_ref on 8 and 16-bit integers after a wrapping fetch_add or fetch_sub:
// the logical value must behave like a T in every later operation (load, compare_exchange, fetch_max, fetch_min).
// Host and device.
#include <cuda/atomic>
#include <cuda/std/atomic>
#include <cuda/std/limits>
#include <cstdio>
#include <cstdint>

#define CHECK(cond, id) do { if (!(cond)) bad |= 1u << (id); } while (0)

template <class A, class T, bool MM> __host__ __device__ unsigned seq(A& a)
{
  using L = cuda::std::numeric_limits<T>;
  unsigned bad = 0;
  T old, e;
  // 0: wrap up, load
  a.store(L::max()); a.fetch_add(T(1));
  CHECK(a.load() == L::min(), 0);
  // 1: strong CAS with the loaded value must succeed
  e = a.load();
  bool ok = a.compare_exchange_strong(e, T(5));
  CHECK(ok && a.load() == T(5), 1);
  if constexpr (MM)
  {
    // 2: fetch_max after a wrap up
    a.store(L::max()); a.fetch_add(T(1));
    old = a.fetch_max(T(5));
    CHECK(old == L::min() && a.load() == T(5), 2);
    // 3: fetch_min after a wrap up
    a.store(L::max()); a.fetch_add(T(1));
    old = a.fetch_min(T(5));
    CHECK(old == L::min() && a.load() == L::min(), 3);
    // 4: fetch_max after a wrap down (min - 1 == max)
    a.store(L::min()); a.fetch_sub(T(1));
    old = a.fetch_max(T(5));
    CHECK(old == L::max() && a.load() == L::max(), 4);
  }
  // 5: weak CAS loop as user code writes it, bounded so a failure cannot hang
  a.store(L::max()); a.fetch_add(T(1));
  e = a.load();
  int tries = 0;
  while (!a.compare_exchange_weak(e, T(e + 1)) && ++tries < 1000) {}
  CHECK(tries < 1000 && a.load() == T(L::min() + 1), 5);
  // 6: fetch_add returns the old value as T
  a.store(L::max());
  old = a.fetch_add(T(1));
  T old2 = a.fetch_add(T(1));
  CHECK(old == L::max() && old2 == L::min(), 6);
  return bad;
}

template <class T> __host__ __device__ void all(unsigned* out)
{
  cuda::std::atomic<T> a1{T(0)};
  out[0] = seq<cuda::std::atomic<T>, T, false>(a1);
  cuda::atomic<T, cuda::thread_scope_device> a2{T(0)};
  out[1] = seq<cuda::atomic<T, cuda::thread_scope_device>, T, true>(a2);
  alignas(4) T arr[4] = {T(0x11), T(0), T(0x22), T(0x33)};
  cuda::std::atomic_ref<T> r(arr[1]);
  out[2] = seq<cuda::std::atomic_ref<T>, T, false>(r);
  if (arr[0] != T(0x11) || arr[2] != T(0x22) || arr[3] != T(0x33)) out[2] |= 1u << 7;
  alignas(4) T arr2[4] = {T(0x11), T(0), T(0x22), T(0x33)};
  cuda::atomic_ref<T, cuda::thread_scope_device> r2(arr2[2]);
  out[3] = seq<cuda::atomic_ref<T, cuda::thread_scope_device>, T, true>(r2);
  if (arr2[0] != T(0x11) || arr2[1] != T(0) || arr2[3] != T(0x33)) out[3] |= 1u << 7;
}

template <class T> __global__ void k(unsigned* out) { all<T>(out); }

template <class T> void go(const char* name)
{
  unsigned h[4] = {0, 0, 0, 0};
  all<T>(h);
  unsigned* d; cudaMallocManaged(&d, 4 * sizeof(unsigned));
  k<T><<<1, 1>>>(d); cudaError_t err = cudaDeviceSynchronize();
  const char* kinds[4] = {"cuda::std::atomic", "cuda::atomic<device>", "cuda::std::atomic_ref", "cuda::atomic_ref<device>"};
  for (int i = 0; i < 4; ++i)
    printf("%-7s %-25s host failed=0x%02x  device failed=0x%02x %s\n", name, kinds[i], h[i], d[i], err ? cudaGetErrorString(err) : "");
  cudaFree(d);
}

int main()
{
  printf("bits: 0 load after wrap, 1 strong CAS, 2 fetch_max after wrap up, 3 fetch_min after wrap up,\n"
         "      4 fetch_max after wrap down, 5 weak CAS loop, 6 fetch_add return values, 7 neighbours modified\n");
  go<int8_t>("int8");
  go<uint8_t>("uint8");
  go<int16_t>("int16");
  go<uint16_t>("uint16");
  go<char>("char");
  go<int32_t>("int32");
}
