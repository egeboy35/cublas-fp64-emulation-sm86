// E24b: accuracy of cuda::fpemu<double> arithmetic at the documented bounds, for the levels E23 did not cover with
// a proper metric: packed mid (1-2 ulp) and low (up to half the mantissa bits lost), normal range only; and the
// unpacked form at high/mid/low, single operation from double inputs, plus special values (documented full range).
// Error = distance in ulps (bit distance) from the correctly rounded native double result.
#include <cuda/fpemu>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using u64 = std::uint64_t;
static const char* opn[6] = {"a + b", "a - b", "a * b", "a / b", "fma(a, b, c)", "sqrt(a)"};

__host__ __device__ inline double dbl(u64 b) { return cuda::std::bit_cast<double>(b); }
__host__ __device__ inline u64 bits(double d) { return cuda::std::bit_cast<u64>(d); }

template <class E>
__host__ __device__ double emu(int op, double a, double b, double c)
{
  const E x(a), y(b), z(c);
  switch (op)
  {
    case 0: return (double) (x + y);
    case 1: return (double) (x - y);
    case 2: return (double) (x * y);
    case 3: return (double) (x / y);
    case 4: return (double) cuda::std::fma(x, y, z);
    default: return (double) cuda::std::sqrt(x);
  }
}

__host__ __device__ inline double native(int op, double a, double b, double c)
{
  switch (op)
  {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    case 3: return a / b;
    case 4: return cuda::std::fma(a, b, c);
    default: return cuda::std::sqrt(a);
  }
}

template <class E>
__global__ void k(int op, const double* A, const double* B, const double* C, double* got, double* ref, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    got[i] = emu<E>(op, A[i], B[i], C[i]);
    ref[i] = native(op, A[i], B[i], C[i]);
  }
}

static std::mt19937_64 rng(99);
static double rnorm(int emax)
{
  const double m = 1.0 + (double) (rng() >> 12) / 0x1p52;
  return std::ldexp((rng() & 1) ? -m : m, (int) (rng() % (2 * emax + 1)) - emax);
}
static void gen(int op, double& a, double& b, double& c)
{
  const int emax = (rng() % 8) ? 200 : 1000;
  a = rnorm(emax), b = rnorm(emax), c = rnorm(emax);
  const u64 r = rng();
  if ((op == 0 || op == 1) && (r & 3) == 0) // cancellation
  {
    b = (op == 0 ? -a : a) * (1.0 + std::ldexp((double) (r >> 8 & 0xffff), -(int) (r >> 30 & 63)));
  }
  if (op == 4 && (r & 3) == 0)
  {
    c = -(a * b) * (1.0 + std::ldexp((double) (r >> 8 & 0xffff), -(int) (r >> 30 & 63)));
  }
  if (op == 5) a = std::fabs(a);
}
static const double sp[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 0x1p-1074, -0x1p-1074, 0x0.fffffffffffffp-1022,
                            0x1p-1022, -0x1p-1022, 0x1.fffffffffffffp+1023, -0x1.fffffffffffffp+1023, 1.0, -1.0,
                            0x1p-537, 0x1p+512};
constexpr int NSP = sizeof(sp) / sizeof(sp[0]);

static bool in_normal_range(double x) { return std::isnormal(x) && std::fabs(x) > 0x1p-1000 && std::fabs(x) < 0x1p1000; }

// distance in ulps, huge for different signs / classes
static u64 ulps(double g, double r)
{
  if (std::isnan(r)) return std::isnan(g) ? 0 : ~0ull;
  if (std::isnan(g) || std::signbit(g) != std::signbit(r)) return ~0ull;
  const u64 x = bits(g) & ~(1ull << 63), y = bits(r) & ~(1ull << 63);
  return x > y ? x - y : y - x;
}

static int fails = 0;

template <class E>
void run(const char* name, u64 bound, bool specials, int ndev, int nhost)
{
  for (int op = 0; op < 6; ++op)
  {
    // random normal-range inputs
    std::vector<double> A(ndev), B(ndev), C(ndev), G(ndev), R(ndev);
    for (int i = 0; i < ndev; ++i) gen(op, A[i], B[i], C[i]);
    // special-value inputs, appended
    std::vector<double> SA, SB, SC;
    if (specials)
      for (int i = 0; i < NSP; ++i)
        for (int j = 0; j < (op == 5 ? 1 : NSP); ++j)
          for (int l = 0; l < (op == 4 ? NSP : 1); ++l) SA.push_back(sp[i]), SB.push_back(sp[j]), SC.push_back(sp[l]);
    const int ns = (int) SA.size(), n = ndev + ns;
    A.insert(A.end(), SA.begin(), SA.end()), B.insert(B.end(), SB.begin(), SB.end()), C.insert(C.end(), SC.begin(), SC.end());
    G.resize(n), R.resize(n);
    double *dA, *dB, *dC, *dG, *dR;
    cudaMalloc(&dA, n * 8), cudaMalloc(&dB, n * 8), cudaMalloc(&dC, n * 8), cudaMalloc(&dG, n * 8), cudaMalloc(&dR, n * 8);
    cudaMemcpy(dA, A.data(), n * 8, cudaMemcpyHostToDevice), cudaMemcpy(dB, B.data(), n * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dC, C.data(), n * 8, cudaMemcpyHostToDevice);
    k<E><<<1024, 256>>>(op, dA, dB, dC, dG, dR, n);
    cudaMemcpy(G.data(), dG, n * 8, cudaMemcpyDeviceToHost), cudaMemcpy(R.data(), dR, n * 8, cudaMemcpyDeviceToHost);
    cudaFree(dA), cudaFree(dB), cudaFree(dC), cudaFree(dG), cudaFree(dR);
    for (int pass = 0; pass < 2; ++pass) // 0 device, 1 host (first nhost random cases and all specials)
    {
      long cnt = 0, over = 0, sbad = 0, one = 0;
      u64 maxd = 0;
      int iw = -1, isb = -1;
      for (int i = 0; i < n; ++i)
      {
        if (pass == 1 && i >= nhost && i < ndev) continue;
        const double g = pass ? emu<E>(op, A[i], B[i], C[i]) : G[i];
        const double r = pass ? native(op, A[i], B[i], C[i]) : R[i];
        if (i < ndev)
        {
          if (!in_normal_range(r) || (op == 4 && !in_normal_range(A[i] * B[i]))) continue;
          ++cnt;
          const u64 d = ulps(g, r);
          one += d == 1;
          if (d > maxd) maxd = d;
          if (d > bound && over++ == 0) iw = i;
        }
        else
        {
          // specials: class and sign must match; finite results within the bound (subnormal: 1 ulp for high)
          const bool ok = std::isnan(r) ? std::isnan(g)
                        : std::isinf(r) || r == 0 ? bits(g) == bits(r)
                                                  : ulps(g, r) <= bound;
          if (!ok && sbad++ == 0) isb = i;
        }
      }
      const bool bad = over || sbad;
      fails += bad;
      printf("%s %-7s %-6s %-12s normal-range %8ld cases, max %llu ulp (bound %llu), %ld over, %ld at 1 ulp", bad ? "FAIL" : "ok  ",
             name, pass ? "host" : "device", opn[op], cnt, (unsigned long long) maxd, (unsigned long long) bound, over, one);
      if (specials) printf("; specials %d, %ld wrong", ns, sbad);
      printf("\n");
      if (iw >= 0)
        printf("     first over: a=%a b=%a c=%a -> %a, ref %a\n", A[iw], B[iw], C[iw], pass ? emu<E>(op, A[iw], B[iw], C[iw]) : G[iw], R[iw]);
      if (isb >= 0)
        printf("     first special: a=%a b=%a c=%a -> %a, ref %a\n", A[isb], B[isb], C[isb],
               pass ? emu<E>(op, A[isb], B[isb], C[isb]) : G[isb], R[isb]);
    }
  }
}

int main()
{
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  printf("# %s, CCCL %d\n", p.name, CCCL_VERSION);
  const int nd = 2000000, nh = 200000;
  using cuda::fpemu_accuracy;
  run<cuda::fp64emu>("high", 0, true, nd, nh); // control, E23 covers it in depth
  run<cuda::fp64emu_mid>("mid", 2, false, nd, nh);
  run<cuda::fp64emu_low>("low", 1ull << 26, false, nd, nh);
  run<cuda::fpemu_unpacked<double, fpemu_accuracy::high>>("u-high", 1, true, nd, nh);
  run<cuda::fpemu_unpacked<double, fpemu_accuracy::mid>>("u-mid", 2, true, nd, nh);
  run<cuda::fpemu_unpacked<double, fpemu_accuracy::low>>("u-low", 1ull << 26, true, nd, nh);
  printf("# failing (level, op, device/host) lines: %d\n", fails);
  return fails != 0;
}
