// Minimal reproducer: cuda::fast_mod_div with a 16-bit divisor type and an 8-bit dividend type.
#include <cuda/cmath>
#include <cuda/std/cstdint>
#include <cstdio>

__global__ void kernel(cuda::fast_mod_div<cuda::std::uint16_t> d, cuda::std::uint8_t x, int* out)
{
  out[0] = static_cast<int>(x / d);
  out[1] = static_cast<int>(x % d);
}

int main()
{
  cuda::fast_mod_div<cuda::std::uint16_t> d16(3);
  cuda::fast_mod_div<cuda::std::uint16_t> d16_7(7);
  cuda::fast_mod_div<cuda::std::int16_t> s16(10);
  cuda::fast_mod_div<cuda::std::uint8_t> d8(3);
  const cuda::std::uint8_t x  = 200;
  const cuda::std::int8_t sx  = 100;
  const cuda::std::uint16_t y = 200;

  printf("host   uint8 200 / fast_mod_div<uint16>(3) = %d, %% = %d   (expected 66, 2)\n", (int) (x / d16), (int) (x % d16));
  printf("host   uint8 200 / fast_mod_div<uint16>(7) = %d, %% = %d   (expected 28, 4)\n", (int) (x / d16_7), (int) (x % d16_7));
  printf("host   int8  100 / fast_mod_div<int16>(10) = %d, %% = %d   (expected 10, 0)\n", (int) (sx / s16), (int) (sx % s16));
  printf("host   uint16 200 / fast_mod_div<uint16>(3) = %d             (expected 66, same types work)\n", (int) (y / d16));
  printf("host   uint8 200 / fast_mod_div<uint8>(3) = %d              (expected 66, same types work)\n", (int) (x / d8));

  int* out;
  cudaMallocManaged(&out, 2 * sizeof(int));
  kernel<<<1, 1>>>(d16, x, out);
  cudaDeviceSynchronize();
  printf("device uint8 200 / fast_mod_div<uint16>(3) = %d, %% = %d   (expected 66, 2)\n", out[0], out[1]);
  return 0;
}
