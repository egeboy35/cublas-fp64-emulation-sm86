// cuRAND host API: one line per (generator, ordering, distribution) with the status, a hash of the
// output and the documented range checks. Run once per library version and diff the outputs.
#include <curand.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t fnv(const void* p, size_t n)
{
  const unsigned char* b = (const unsigned char*) p;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
  return h;
}

struct G { curandRngType_t t; const char* name; bool quasi; bool q64; };
struct O { curandOrdering_t o; const char* name; };

static const G gens[] = {
  {CURAND_RNG_PSEUDO_XORWOW, "XORWOW", false, false},
  {CURAND_RNG_PSEUDO_MRG32K3A, "MRG32K3A", false, false},
  {CURAND_RNG_PSEUDO_MTGP32, "MTGP32", false, false},
  {CURAND_RNG_PSEUDO_MT19937, "MT19937", false, false},
  {CURAND_RNG_PSEUDO_PHILOX4_32_10, "PHILOX", false, false},
  {CURAND_RNG_QUASI_SOBOL32, "SOBOL32", true, false},
  {CURAND_RNG_QUASI_SCRAMBLED_SOBOL32, "SSOBOL32", true, false},
  {CURAND_RNG_QUASI_SOBOL64, "SOBOL64", true, true},
  {CURAND_RNG_QUASI_SCRAMBLED_SOBOL64, "SSOBOL64", true, true},
};
static const O porders[] = {
  {CURAND_ORDERING_PSEUDO_DEFAULT, "DEFAULT"}, {CURAND_ORDERING_PSEUDO_BEST, "BEST"},
  {CURAND_ORDERING_PSEUDO_SEEDED, "SEEDED"}, {CURAND_ORDERING_PSEUDO_LEGACY, "LEGACY"},
  {CURAND_ORDERING_PSEUDO_DYNAMIC, "DYNAMIC"},
};

static size_t N = (1 << 20);

template <class T>
static void report(const char* tag, curandStatus_t st, T* d, size_t n, double lo, double hi, bool lo_open, bool hi_open)
{
  if (st != CURAND_STATUS_SUCCESS) { printf("%s status=%d\n", tag, (int) st); return; }
  cudaDeviceSynchronize();
  std::vector<T> h(n);
  cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  size_t bad = 0, nonfinite = 0;
  double s = 0, s2 = 0;
  for (size_t i = 0; i < n; ++i)
  {
    const double v = (double) h[i];
    if (!std::isfinite(v)) { ++nonfinite; continue; }
    if (v < lo || v > hi || (lo_open && v == lo) || (hi_open && v == hi)) ++bad;
    s += v; s2 += v * v;
  }
  const double m = s / n, var = s2 / n - m * m;
  printf("%s status=0 hash=%016llx out_of_range=%zu nonfinite=%zu mean=%.6g var=%.6g\n", tag, (unsigned long long) fnv(h.data(), n * sizeof(T)),
         bad, nonfinite, m, var);
}

int main(int argc, char** argv)
{
  if (argc > 1) N = strtoull(argv[1], nullptr, 10);
  int ver = 0;
  curandGetVersion(&ver);
  printf("# curand version %d, n = %zu\n", ver, N);
  void* d;
  cudaMalloc(&d, N * 8 + 64);
  for (const G& g : gens)
  {
    const int no = g.quasi ? 1 : 5;
    for (int oi = 0; oi < no; ++oi)
    {
      const char* oname = g.quasi ? "QUASI" : porders[oi].name;
      for (int dims : {1, 7})
      {
        if (!g.quasi && dims != 1) continue;
        curandGenerator_t gen;
        if (curandCreateGenerator(&gen, g.t) != CURAND_STATUS_SUCCESS) { printf("%s create failed\n", g.name); continue; }
        if (!g.quasi) { curandSetGeneratorOrdering(gen, porders[oi].o); curandSetPseudoRandomGeneratorSeed(gen, 1234567ull); }
        else curandSetQuasiRandomGeneratorDimensions(gen, dims);
        char tag[160];
        auto T = [&](const char* dist) { snprintf(tag, sizeof tag, "%-8s %-7s d%d %-22s", g.name, oname, dims, dist); return tag; };
        auto reset = [&]() { curandSetGeneratorOffset(gen, 0); };
        reset();
        if (g.q64) report(T("u64"), curandGenerateLongLong(gen, (unsigned long long*) d, N), (unsigned long long*) d, N, 0, 1.9e19, false, false);
        else report(T("u32"), curandGenerate(gen, (unsigned*) d, N), (unsigned*) d, N, 0, 4294967295.0, false, false);
        reset(); report(T("uniform f (0,1]"), curandGenerateUniform(gen, (float*) d, N), (float*) d, N, 0, 1, true, false);
        reset(); report(T("uniform d (0,1]"), curandGenerateUniformDouble(gen, (double*) d, N), (double*) d, N, 0, 1, true, false);
        reset(); report(T("normal f (1,2)"), curandGenerateNormal(gen, (float*) d, N, 1.0f, 2.0f), (float*) d, N, -1e30, 1e30, false, false);
        reset(); report(T("normal d (1,2)"), curandGenerateNormalDouble(gen, (double*) d, N, 1.0, 2.0), (double*) d, N, -1e300, 1e300, false, false);
        reset(); report(T("lognormal f (0,0.5)"), curandGenerateLogNormal(gen, (float*) d, N, 0.0f, 0.5f), (float*) d, N, 0, 1e30, true, false);
        reset(); report(T("lognormal d (0,0.5)"), curandGenerateLogNormalDouble(gen, (double*) d, N, 0.0, 0.5), (double*) d, N, 0, 1e300, true, false);
        for (double lam : {0.25, 7.5, 1000.0, 1e6})
        {
          char dn[40]; snprintf(dn, sizeof dn, "poisson %g", lam);
          reset(); report(T(dn), curandGeneratePoisson(gen, (unsigned*) d, N, lam), (unsigned*) d, N, 0, 4294967295.0, false, false);
        }
        // offset: generating from offset k must equal elements k.. of a run from 0
        if (!g.quasi && porders[oi].o != CURAND_ORDERING_PSEUDO_DYNAMIC)
        {
          std::vector<unsigned> a(N), b(N);
          reset(); curandGenerate(gen, (unsigned*) d, N); cudaMemcpy(a.data(), d, N * 4, cudaMemcpyDeviceToHost);
          curandSetGeneratorOffset(gen, 1000); curandStatus_t st = curandGenerate(gen, (unsigned*) d, N - 1000);
          cudaMemcpy(b.data(), d, (N - 1000) * 4, cudaMemcpyDeviceToHost);
          printf("%s status=%d offset_matches=%d\n", T("offset 1000"), (int) st, (int) (memcmp(a.data() + 1000, b.data(), (N - 1000) * 4) == 0));
        }
        curandDestroyGenerator(gen);
      }
    }
  }
  {
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_PHILOX4_32_10);
    printf("PHILOX odd normal f status=%d (expected %d)\n", (int) curandGenerateNormal(gen, (float*) d, 1001, 0, 1), (int) CURAND_STATUS_LENGTH_NOT_MULTIPLE);
    curandDestroyGenerator(gen);
  }
  return 0;
}
