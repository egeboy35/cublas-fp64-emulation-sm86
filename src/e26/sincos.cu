// E35: cuda::sincos (used by cuda::std::complex exp/polar) against std::sin / std::cos (glibc) on the host and
// ::sin / ::cos on the device, double and float, error in ulps of the reference.
#include <cuda/cmath>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

template <class T>
__global__ void k(const T* x, T* out, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    const auto [s, c] = cuda::sincos(x[i]);
    out[4 * i] = s, out[4 * i + 1] = c, out[4 * i + 2] = sin(x[i]), out[4 * i + 3] = cos(x[i]);
  }
}

static std::mt19937_64 rng(67);
template <class T>
static double ulp_err(T got, T ref)
{
  if (std::isnan(ref)) return std::isnan(got) ? 0 : 1e30;
  const T u = std::nextafter(std::fabs(ref), (T) INFINITY) - std::fabs(ref);
  return std::fabs((double) got - (double) ref) / (double) u;
}

template <class T>
void run(const char* tn)
{
  const int n = 1 << 21;
  std::vector<T> x(n), out(4 * n);
  for (int i = 0; i < n; ++i)
  {
    const int r = (int) (rng() % 4);
    const double m = 1 + (double) (rng() >> 11) / 0x1p53;
    const int e = r == 0 ? (int) (rng() % (sizeof(T) == 4 ? 127 : 1023)) : r == 1 ? (int) (rng() % 30) - 30 : (int) (rng() % 12);
    x[i] = (T) std::ldexp((rng() & 1) ? -m : m, e);
  }
  T *dx, *dout;
  cudaMalloc(&dx, n * sizeof(T)), cudaMalloc(&dout, 4 * n * sizeof(T));
  cudaMemcpy(dx, x.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  k<T><<<512, 256>>>(dx, dout, n);
  cudaMemcpy(out.data(), dout, 4 * n * sizeof(T), cudaMemcpyDeviceToHost);
  cudaFree(dx), cudaFree(dout);
  double wh = 0, wd = 0;
  int ih = 0, id = 0;
  long bh = 0, bd = 0;
  for (int i = 0; i < n; ++i)
  {
    const auto [s, c] = cuda::sincos(x[i]);
    const double eh = std::max(ulp_err(s, std::sin(x[i])), ulp_err(c, std::cos(x[i])));
    const double ed = std::max(ulp_err(out[4 * i], out[4 * i + 2]), ulp_err(out[4 * i + 1], out[4 * i + 3]));
    if (eh > wh) wh = eh, ih = i;
    if (ed > wd) wd = ed, id = i;
    bh += eh > 2, bd += ed > 2;
  }
  printf("%s cuda::sincos<%s>: host vs glibc: %ld beyond 2 ulp (worst %.3g at x=%a); device vs ::sin/::cos: %ld beyond 2 ulp (worst %.3g at x=%a)\n",
         (bh || bd) ? "FAIL" : "ok  ", tn, bh, wh, (double) x[ih], bd, wd, (double) x[id]);
  const auto [s, c] = cuda::sincos(x[ih]);
  printf("     host worst: sincos -> (%a, %a), glibc (%a, %a)\n", (double) s, (double) c, (double) std::sin(x[ih]), (double) std::cos(x[ih]));
}

int main()
{
  printf("# CCCL %d\n", CCCL_VERSION);
  run<double>("double");
  run<float>("float");
}
