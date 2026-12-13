#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda_fp16.h>
#include <cstdio>

int main()
{
  auto h = [](unsigned short b) { return cuda::std::bit_cast<__half>(b); };
  __half r = cuda::std::fma(h(0x61c0), h(0x5578), h(0x10a0)); // exact value 64400.0005646
  printf("%#06x (correctly rounded: 0x7bdd)\n", cuda::std::bit_cast<unsigned short>(r)); // 0x7bdc on the host
}
