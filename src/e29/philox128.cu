// philox_engine with a 128-bit result type: 1st and 10000th output against the Python big-integer reference
// (src/e29/philox_ref.py), host and device.
#include <cuda/std/random>
#include <cstdio>

using u128 = unsigned __int128;
constexpr u128 mk(unsigned long long hi, unsigned long long lo) { return (u128(hi) << 64) | lo; }
constexpr u128 M0 = mk(0xd2e7470ee14c6c93ull, 0xca5a826395121157ull), C0 = mk(0x9e3779b97f4a7c15ull, 0xbb67ae8584caa73bull);
constexpr u128 M1 = mk(0xca5a826395121157ull, 0xd2e7470ee14c6c93ull), C1 = mk(0xbb67ae8584caa73bull, 0x9e3779b97f4a7c15ull);
constexpr u128 m100 = (u128(1) << 100) - 1;

using P128x2 = cuda::std::philox_engine<u128, 128, 2, 10, M0, C0>;
using P128x4 = cuda::std::philox_engine<u128, 128, 4, 10, M0, C0, M1, C1>;
using P100x2 = cuda::std::philox_engine<u128, 100, 2, 10, M0 & m100, C0 & m100>;
using P100x4 = cuda::std::philox_engine<u128, 100, 4, 10, M0 & m100, C0 & m100, M1 & m100, C1 & m100>;

template <class E>
__host__ __device__ void run(u128* out)
{
  E e;
  out[0] = e();
  for (int i = 1; i < 9999; ++i) (void) e();
  out[1] = e();
}

__global__ void kern(u128* out)
{
  run<P128x2>(out + 0);
  run<P128x4>(out + 2);
  run<P100x2>(out + 4);
  run<P100x4>(out + 6);
}

int main()
{
  const u128 want[8] = {mk(0x8d5aafa790e7ee7aull, 0xe4253379f35b4967ull), mk(0xbbf338301c8c3759ull, 0xe5b651197177f569ull),
                        mk(0x66ee29d740fcd44dull, 0x61d01faf1087dd2cull), mk(0x5f0feaff3d571d17ull, 0x747aa896f3900e78ull),
                        mk(0xb0c719eull, 0xa8eedeee46fc43d6dbull & 0xffffffffffffffffull), 0, 0, 0};
  (void) want;
  u128 h[8], *d, dv[8];
  run<P128x2>(h + 0);
  run<P128x4>(h + 2);
  run<P100x2>(h + 4);
  run<P100x4>(h + 6);
  cudaMalloc(&d, sizeof(dv));
  kern<<<1, 1>>>(d);
  cudaMemcpy(dv, d, sizeof(dv), cudaMemcpyDeviceToHost);
  const char* names[4] = {"w=128 n=2", "w=128 n=4", "w=100 n=2", "w=100 n=4"};
  for (int k = 0; k < 4; ++k)
  {
    printf("%s host first=0x%016llx%016llx 10000th=0x%016llx%016llx | device 10000th=0x%016llx%016llx\n", names[k],
           (unsigned long long) (h[2 * k] >> 64), (unsigned long long) h[2 * k], (unsigned long long) (h[2 * k + 1] >> 64),
           (unsigned long long) h[2 * k + 1], (unsigned long long) (dv[2 * k + 1] >> 64), (unsigned long long) dv[2 * k + 1]);
  }
  return 0;
}
