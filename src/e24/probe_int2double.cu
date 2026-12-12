// Can the free conversion functions __int2double/__uint2double/__ll2double/__ull2double/__float2double of
// cuda::fpemu be called? The packed and unpacked overloads share the template and parameter lists.
#include <cuda/fpemu>
#include <cstdio>

int main()
{
  using cuda::fpemu_accuracy;
#ifdef PROBE_PACKED
  cuda::fp64emu e = cuda::__int2double<fpemu_accuracy::high>(5);
#else
  cuda::fpemu_unpacked<double> e = cuda::__ll2double<fpemu_accuracy::high>(5ll);
#endif
  printf("%g\n", (double) e);
}
