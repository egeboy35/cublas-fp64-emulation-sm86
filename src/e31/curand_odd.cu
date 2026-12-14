// curandGenerateNormal / LogNormal with an odd n: documented to return CURAND_STATUS_LENGTH_NOT_MULTIPLE for
// pseudorandom generators. Does any generator accept it, and does it write past n?
#include <curand.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

int main()
{
  struct { curandRngType_t t; const char* n; } gens[] = {
    {CURAND_RNG_PSEUDO_XORWOW, "XORWOW"}, {CURAND_RNG_PSEUDO_MRG32K3A, "MRG32K3A"}, {CURAND_RNG_PSEUDO_MTGP32, "MTGP32"},
    {CURAND_RNG_PSEUDO_MT19937, "MT19937"}, {CURAND_RNG_PSEUDO_PHILOX4_32_10, "PHILOX"}};
  const size_t guard = 64;
  for (auto g : gens)
    for (size_t n : {(size_t) 1, (size_t) 3, (size_t) 5, (size_t) 7, (size_t) 1001, (size_t) 4097, (size_t) (1 << 20) + 1})
      for (int dist = 0; dist < 4; ++dist)
      {
        const bool dbl = dist & 1;
        const size_t es = dbl ? 8 : 4;
        unsigned char* d;
        cudaMalloc(&d, (n + guard) * es);
        cudaMemset(d, 0xAB, (n + guard) * es);
        curandGenerator_t gen;
        curandCreateGenerator(&gen, g.t);
        curandStatus_t st;
        if (dist == 0) st = curandGenerateNormal(gen, (float*) d, n, 0, 1);
        else if (dist == 1) st = curandGenerateNormalDouble(gen, (double*) d, n, 0, 1);
        else if (dist == 2) st = curandGenerateLogNormal(gen, (float*) d, n, 0, 1);
        else st = curandGenerateLogNormalDouble(gen, (double*) d, n, 0, 1);
        cudaError_t ce = cudaDeviceSynchronize();
        std::vector<unsigned char> h((n + guard) * es);
        cudaMemcpy(h.data(), d, h.size(), cudaMemcpyDeviceToHost);
        size_t over = 0, unwritten = 0;
        for (size_t i = n * es; i < h.size(); ++i) over += h[i] != 0xAB;
        for (size_t i = 0; i < n; ++i)
        {
          bool all = true;
          for (size_t b = 0; b < es; ++b) all &= h[i * es + b] == 0xAB;
          unwritten += all;
        }
        if (st == CURAND_STATUS_SUCCESS)
          printf("%-8s %-14s n=%-8zu status=%d cuda=%d bytes_written_past_n=%zu elements_left_unwritten=%zu\n", g.n,
                 dist == 0 ? "normal f" : dist == 1 ? "normal d" : dist == 2 ? "lognormal f" : "lognormal d", n, (int) st, (int) ce, over, unwritten);
        curandDestroyGenerator(gen);
        cudaFree(d);
      }
  printf("(only generators that accepted the odd n are listed)\n");
}
