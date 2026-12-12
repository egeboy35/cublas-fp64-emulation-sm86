// Minimal reproducer: cuda::ipow returns 0 when the exact result is 2^(N-1) for a power-of-two base.
#include <cuda/cmath>
#include <cuda/std/cstdint>
#include <cstdio>

__global__ void kernel(unsigned long long* out)
{
  out[0] = cuda::ipow(2u, 31u);
  out[1] = cuda::ipow(0x80000000u, 1u);
  out[2] = (unsigned long long) (long long) cuda::ipow(-2, 31);
  out[3] = cuda::ipow(cuda::std::uint8_t{2}, 7);
  out[4] = cuda::ipow(2ull, 63ull);
  out[5] = cuda::ipow(2u, 30u);
}

int main()
{
  printf("host   ipow(2u, 31u)          = %u (expected 2147483648)\n", cuda::ipow(2u, 31u));
  printf("host   ipow(0x80000000u, 1u)  = %u (expected 2147483648)\n", cuda::ipow(0x80000000u, 1u));
  printf("host   ipow(-2, 31)           = %d (expected -2147483648)\n", cuda::ipow(-2, 31));
  printf("host   ipow(uint8_t{2}, 7)    = %d (expected 128)\n", (int) cuda::ipow(cuda::std::uint8_t{2}, 7));
  printf("host   ipow(2ull, 63ull)      = %llu (expected 9223372036854775808)\n", cuda::ipow(2ull, 63ull));
  printf("host   ipow(2u, 30u)          = %u (expected 1073741824)\n", cuda::ipow(2u, 30u));
  unsigned long long* out;
  cudaMallocManaged(&out, 6 * sizeof(unsigned long long));
  kernel<<<1, 1>>>(out);
  cudaDeviceSynchronize();
  printf("device %llu %llu %lld %llu %llu %llu\n", out[0], out[1], (long long) out[2], out[3], out[4], out[5]);
  return 0;
}
