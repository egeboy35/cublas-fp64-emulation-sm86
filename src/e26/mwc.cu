// E32: cuda::experimental::mwc64x32 / mwc128x32 (new, experimental): the logarithmic discard() against stepping,
// discard(a) then discard(b) against discard(a + b), the documented period of mwc64x32 (discard(P) returns to the
// start), stream I/O round trips, and host/device agreement.
#include <cuda/experimental/random.cuh>
#include <cstdio>
#include <random>
#include <sstream>
#include <vector>

namespace cudax = cuda::experimental;
static int fails = 0;
static std::mt19937_64 rng(41);

template <class E>
static void check(bool ok, const char* what, long& bad, const char* name, unsigned long long info)
{
  if (!ok && bad++ == 0) printf("     %s %s first failure at %llu\n", name, what, info);
}

template <class E>
__global__ void k_discard(const unsigned long long* seeds, const unsigned long long* counts, unsigned* out, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    E e(seeds[i]);
    e.discard(counts[i]);
    out[2 * i] = e(), out[2 * i + 1] = e();
  }
}

template <class E>
void run(const char* name, unsigned long long period)
{
  long bad_step = 0, bad_split = 0, bad_period = 0, bad_io = 0, bad_dev = 0;
  // 1. discard(n) == n steps, around the jump threshold and beyond
  for (unsigned long long seed : {0ull, 1ull, 2ull, 0xFFFFFFFFFFFFFFFFull, 0x123456789ABCDEFull})
  {
    E stepped(seed);
    for (unsigned long long n = 0; n <= 3000000; ++n)
    {
      if (n < 1100 || n % 997 == 0 || (n & (n - 1)) == 0)
      {
        E jumped(seed);
        jumped.discard(n);
        check<E>(jumped == stepped, "discard(n) != n steps", bad_step, name, n);
      }
      stepped();
    }
  }
  // 2. discard(a); discard(b) == discard(a + b)
  for (int t = 0; t < 20000; ++t)
  {
    const unsigned long long s = rng(), a = rng() >> (rng() % 64), b = rng() >> (rng() % 64);
    if (a + b < a) continue;
    E x(s), y(s);
    x.discard(a), x.discard(b), y.discard(a + b);
    check<E>(x == y, "discard(a)+discard(b) != discard(a+b)", bad_split, name, a);
  }
  // 3. period (mwc64x32 only: it fits in unsigned long long)
  if (period)
    for (int t = 0; t < 2000; ++t)
    {
      const unsigned long long s = t < 4 ? (unsigned long long) t : rng(), k = rng() % 100000;
      E x(s), y(s), z(s);
      x.discard(period);
      check<E>(x == y, "discard(period) does not return to the start", bad_period, name, s);
      z.discard(period + k), y.discard(k);
      check<E>(z == y, "discard(period + k) != discard(k)", bad_period, name, k);
    }
  // 4. stream round trip
  for (int t = 0; t < 2000; ++t)
  {
    E x(rng());
    x.discard(rng() % 1000000);
    std::stringstream ss;
    ss << x;
    E y;
    ss >> y;
    check<E>(!ss.fail() && x == y, "operator<< / operator>> round trip", bad_io, name, (unsigned long long) t);
  }
  // 5. device == host
  const int n = 4096;
  std::vector<unsigned long long> seeds(n), counts(n);
  std::vector<unsigned> out(2 * n);
  for (int i = 0; i < n; ++i) seeds[i] = rng(), counts[i] = (i % 4 == 0) ? rng() % 500 : rng() >> (rng() % 64);
  unsigned long long *ds, *dc;
  unsigned* dout;
  cudaMalloc(&ds, n * 8), cudaMalloc(&dc, n * 8), cudaMalloc(&dout, n * 8);
  cudaMemcpy(ds, seeds.data(), n * 8, cudaMemcpyHostToDevice), cudaMemcpy(dc, counts.data(), n * 8, cudaMemcpyHostToDevice);
  k_discard<E><<<32, 128>>>(ds, dc, dout, n);
  cudaMemcpy(out.data(), dout, n * 8, cudaMemcpyDeviceToHost);
  cudaFree(ds), cudaFree(dc), cudaFree(dout);
  for (int i = 0; i < n; ++i)
  {
    E e(seeds[i]);
    e.discard(counts[i]);
    const unsigned a = e(), b = e();
    check<E>(a == out[2 * i] && b == out[2 * i + 1], "device != host", bad_dev, name, counts[i]);
  }
  const long bad = bad_step + bad_split + bad_period + bad_io + bad_dev;
  fails += bad != 0;
  printf("%s %-9s discard vs stepping %ld, split %ld, period %ld, I/O %ld, device %ld failures\n", bad ? "FAIL" : "ok  ", name,
         bad_step, bad_split, bad_period, bad_io, bad_dev);
}

int main()
{
  printf("# CCCL %d\n", CCCL_VERSION);
  run<cudax::mwc64x32>("mwc64x32", (0xFFF145F8ull * (1ull << 32) - 2) / 2);
  run<cudax::mwc128x32>("mwc128x32", 0);
  printf("# failing engines: %d\n", fails);
  return fails != 0;
}
