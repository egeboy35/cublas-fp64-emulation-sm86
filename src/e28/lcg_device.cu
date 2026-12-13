// What does linear_congruential_engine<uint32_t, 1664525, 1013904223, 0>::discard do on the device?
// (On the host it divides by zero and the process dies with SIGFPE.)
#include <cuda/std/random>
#include <cstdio>

using E = cuda::std::linear_congruential_engine<cuda::std::uint32_t, 1664525u, 1013904223u, 0>;

__global__ void k(unsigned* out)
{
  E e;
  e.discard(1000);
  out[0] = e();
  E f;
  for (int i = 0; i < 1000; ++i) f();
  out[1] = f();
}

int main()
{
  unsigned* d; cudaMalloc(&d, 8);
  k<<<1, 1>>>(d);
  cudaError_t err = cudaDeviceSynchronize();
  unsigned h[2] = {0, 0};
  cudaMemcpy(h, d, 8, cudaMemcpyDeviceToHost);
  printf("kernel: %s\n", cudaGetErrorString(err));
  printf("device discard(1000) then next: %u, stepping 1001 times: %u -> %s\n", h[0], h[1], h[0] == h[1] ? "same" : "DIFFERENT");
}
