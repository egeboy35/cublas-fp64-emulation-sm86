// Prints fp64emu fma results for exact cancellations (a*b == -c), host side.
#include <cuda/fpemu>
#include <cuda/std/bit>
#include <cstdint>
#include <cstdio>

static void show(const char* name, double a, double b, double c)
{
  cuda::fp64emu ea = a, eb = b, ec = c;
  double r[5] = {(double) fma(ea, eb, ec), (double) cuda::__fma_rn(ea, eb, ec), (double) cuda::__fma_rz(ea, eb, ec),
                 (double) cuda::__fma_ru(ea, eb, ec), (double) cuda::__fma_rd(ea, eb, ec)};
  printf("%-28s", name);
  for (double x : r)
  {
    printf(" %016llx(%g)", (unsigned long long) cuda::std::bit_cast<std::uint64_t>(x), x);
  }
  printf("\n");
}

int main()
{
  show("2*3-6", 2.0, 3.0, -6.0);
  show("-2*3+6", -2.0, 3.0, 6.0);
  show("1.5e300*1e-300 style", 0x1.8p+1000, 0x1p-1000, -3.0);
  show("2^-500*2^-500-2^-1000", 0x1p-500, 0x1p-500, -0x1p-1000);
  show("1*1-1", 1.0, 1.0, -1.0);
  show("0*0+0", 0.0, 0.0, 0.0);
  show("0*1-0", 0.0, 1.0, -0.0);
  show("1e300*1e10-p", 1e300, 1e10, -(1e300 * 1e10));
  show("1e-300*1e-10-p", 1e-300, 1e-10, -(1e-300 * 1e-10));
  return 0;
}
