// fp64mp2 floor / ceil / trunc / round / rint / nearbyint / modf / fmod / remainder against binary128,
// with the fraction or the tie in either limb; host and device.
#include <cuda/fpmp>
#include <cstdio>
#include <cmath>
#include <random>
#include <quadmath.h>

using Q = __float128;
using M = cuda::fp64mp2;
constexpr int NF = 9;
const char* names[NF] = {"floor", "ceil", "trunc", "round", "rint", "nearbyint", "modf.frac", "fmod(x,y)", "remainder(x,y)"};

__host__ __device__ M f(int k, M x, M y)
{
  switch (k)
  {
    case 0: return cuda::floor(x);
    case 1: return cuda::ceil(x);
    case 2: return cuda::trunc(x);
    case 3: return cuda::round(x);
    case 4: return cuda::rint(x);
    case 5: return cuda::nearbyint(x);
    case 6: { M ip; return cuda::modf(x, &ip); }
    case 7: return cuda::fmod(x, y);
    default: return cuda::remainder(x, y);
  }
}

__global__ void kern(const double* h, const double* l, const double* yh, const double* yl, double* o, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    for (int k = 0; k < NF; ++k)
    {
      M r = f(k, M(h[i], l[i]), M(yh[i], yl[i]));
      o[(i * NF + k) * 2] = r.hi(); o[(i * NF + k) * 2 + 1] = r.lo();
    }
}

static Q ref(int k, Q x, Q y)
{
  switch (k)
  {
    case 0: return floorq(x);
    case 1: return ceilq(x);
    case 2: return truncq(x);
    case 3: return roundq(x);
    case 4: case 5: return rintq(x);
    case 6: { Q ip; return modfq(x, &ip); }
    case 7: return fmodq(x, y);
    default: return remainderq(x, y);
  }
}

int main(int argc, char** argv)
{
  const int only = argc > 1 ? atoi(argv[1]) : -1;
  const int n = 1 << 16;
  double *h, *l, *yh, *yl, *o;
  cudaMallocManaged(&h, n * 8); cudaMallocManaged(&l, n * 8); cudaMallocManaged(&yh, n * 8); cudaMallocManaged(&yl, n * 8);
  cudaMallocManaged(&o, n * NF * 16);
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> u(0, 1);
  for (int i = 0; i < n; ++i)
  {
    const int kind = i % 4;
    double hh, ll;
    if (kind == 0) { hh = std::ldexp(std::floor(u(rng) * 0x1p20), 33 + (int) (u(rng) * 40)); ll = std::ldexp(u(rng) - 0.5, (int) std::ilogb(hh) - 53) ; ll = std::ldexp(std::round(std::ldexp(ll, 4)), -4); } // integer hi, fraction in lo
    else if (kind == 1) { hh = std::floor(u(rng) * 1000) + 0.5; ll = std::ldexp(u(rng) - 0.5, -55 - (int) (u(rng) * 40)); } // ties broken by lo
    else if (kind == 2) { hh = std::floor(u(rng) * 1000); ll = std::ldexp(u(rng) - 0.5, -55 - (int) (u(rng) * 40)); } // integers nudged by lo
    else { hh = (u(rng) - 0.5) * 1e6; ll = std::ldexp(u(rng) - 0.5, std::ilogb(hh) - 53); }
    if (rng() & 1) { hh = -hh; ll = -ll; }
    // normalize the pair
    const double s = hh + ll; ll = ll - (s - hh); hh = s;
    h[i] = hh; l[i] = ll;
    const double y = (rng() & 1) ? std::ldexp(u(rng) + 1, (int) (u(rng) * 8)) : 3.0;
    yh[i] = y; yl[i] = (rng() & 3) ? 0.0 : std::ldexp(u(rng) - 0.5, std::ilogb(y) - 60);
  }
  kern<<<(n + 255) / 256, 256>>>(h, l, yh, yl, o, n);
  cudaDeviceSynchronize();
  long bad_h[NF] = {}, bad_d[NF] = {};
  int shown = 0;
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < NF; ++k)
    {
      const Q x = (Q) h[i] + (Q) l[i], y = (Q) yh[i] + (Q) yl[i];
      const Q r = ref(k, x, y);
      const M rh = f(k, M(h[i], l[i]), M(yh[i], yl[i]));
      const Q vh = (Q) rh.hi() + (Q) rh.lo();
      const Q vd = (Q) o[(i * NF + k) * 2] + (Q) o[(i * NF + k) * 2 + 1];
      const Q tol = fabsq(r) * 0x1p-104Q;
      const bool bh = fabsq(vh - r) > tol, bd = fabsq(vd - r) > tol;
      bad_h[k] += bh; bad_d[k] += bd;
      if ((bh || bd) && shown < 12 && (only < 0 || only == k))
      {
        ++shown;
        char xs[64], rs[64], hs[64], ds[64];
        quadmath_snprintf(xs, 64, "%.36Qg", x); quadmath_snprintf(rs, 64, "%.36Qg", r);
        quadmath_snprintf(hs, 64, "%.36Qg", vh); quadmath_snprintf(ds, 64, "%.36Qg", vd);
        printf("%s x=(%a, %a) y=(%a, %a)\n   x=%s\n   ref %s\n   host %s\n   dev  %s\n", names[k], h[i], l[i], yh[i], yl[i], xs, rs, hs, ds);
      }
    }
  for (int k = 0; k < NF; ++k) printf("%-15s wrong host %6ld device %6ld of %d\n", names[k], bad_h[k], bad_d[k], n);
}
