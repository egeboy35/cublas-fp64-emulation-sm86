// E5 compile probes: which DeviceBatchedTopK configurations CCCL 3.5.0 accepts for sm_86.
// Build each with -DPROBE=<n>; only compilation matters.
#define CUB_DISABLE_TOPK_UNSUPPORTED_ARCH_ASSERT_PROBE 0
#if PROBE == 14
#define CUB_DISABLE_TOPK_UNSUPPORTED_ARCH_ASSERT
#endif
#include <cub/device/device_batched_topk.cuh>
#include <cuda/iterator>
#include <cstdint>

struct seg_ptr_f { float* b; __host__ __device__ float* operator()(int i) const { return b + i * 64; } };
struct seg_ptr_d { double* b; __host__ __device__ double* operator()(int i) const { return b + i * 64; } };
struct seg_ptr_i { int* b; __host__ __device__ int* operator()(int i) const { return b + i * 64; } };

namespace ex = cuda::execution;
static auto unsorted_nd() { return ex::require(ex::determinism::not_guaranteed, ex::tie_break::unspecified, ex::output_ordering::unsorted); }

int main()
{
  float* f = nullptr; double* d = nullptr; int* v = nullptr; size_t tb = 0;
  auto fi = cuda::transform_iterator(cuda::counting_iterator<int>(0), seg_ptr_f{f});
  auto di = cuda::transform_iterator(cuda::counting_iterator<int>(0), seg_ptr_d{d});
  auto vi = cuda::transform_iterator(cuda::counting_iterator<int>(0), seg_ptr_i{v});
  cudaError_t e = cudaSuccess;
#if PROBE == 1
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, cuda::args::constant<8192>{}, 8, 4, unsorted_nd());
#elif PROBE == 2
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, cuda::args::constant<8193>{}, 8, 4, unsorted_nd());
#elif PROBE == 3
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, di, di, cuda::args::constant<4096>{}, 8, 4, unsorted_nd());
#elif PROBE == 4
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, di, di, cuda::args::constant<4097>{}, 8, 4, unsorted_nd());
#elif PROBE == 5
  e = cub::DeviceBatchedTopK::MaxPairs(nullptr, tb, fi, fi, vi, vi, cuda::args::constant<4096>{}, 8, 4, unsorted_nd());
#elif PROBE == 6
  e = cub::DeviceBatchedTopK::MaxPairs(nullptr, tb, fi, fi, vi, vi, cuda::args::constant<4097>{}, 8, 4, unsorted_nd());
#elif PROBE == 7
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, cuda::args::constant<64>{}, 8, 4,
        ex::require(ex::determinism::run_to_run, ex::tie_break::unspecified, ex::output_ordering::unsorted));
#elif PROBE == 8
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, cuda::args::constant<64>{}, 8, 4,
        ex::require(ex::determinism::not_guaranteed, ex::tie_break::unspecified, ex::output_ordering::sorted));
#elif PROBE == 9
  int n = 64;
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, n, 8, 4, unsorted_nd());
#elif PROBE == 10
  uint8_t n = 64;
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, n, 8, 4, unsorted_nd());
#elif PROBE == 11
  uint16_t n = 64;
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, n, 8, 4, unsorted_nd());
#elif PROBE == 12
  int* dk = nullptr;
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, cuda::args::constant<64>{},
        cuda::args::deferred_sequence{dk, cuda::args::bounds<-8, 64>()}, 4, unsorted_nd());
#elif PROBE == 13
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, cuda::args::constant<64>{}, 8, 4);
#elif PROBE == 14
  e = cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, fi, fi, cuda::args::constant<64>{}, 8, 4,
        ex::require(ex::determinism::run_to_run, ex::tie_break::unspecified, ex::output_ordering::unsorted));
#endif
  return (int)e;
}
