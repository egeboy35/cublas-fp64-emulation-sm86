// Checks fma16.cu output against the correctly rounded fma for binary16 / bfloat16, computed with __float128.
// x * y is exact in binary128; x * y + z is exact for half and rounded once for bfloat16 only when the exponents
// are very far apart, where the larger operand decides the result anyway.
#include <quadmath.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

typedef __float128 q;

struct Fmt { int mant, bias, emax_enc; };
static const Fmt H = {10, 15, 31}, B = {7, 127, 255};

static q decode(uint16_t v, Fmt f)
{
  int s = v >> 15, e = (v >> f.mant) & f.emax_enc, m = v & ((1 << f.mant) - 1);
  q r;
  if (e == f.emax_enc) r = m ? nanq("") : (q) INFINITY;
  else if (e == 0) r = ldexpq((q) m, 1 - f.bias - f.mant);
  else r = ldexpq((q) (m | (1 << f.mant)), e - f.bias - f.mant);
  return s ? -r : r;
}

// round x to the format, ties to even; returns the encoding
static uint16_t encode(q x, Fmt f)
{
  if (isnanq(x)) return 0x7FFF;
  const uint16_t sign = uint16_t((signbitq(x) ? 1 : 0) << 15);
  q a = fabsq(x);
  if (isinfq(a)) return uint16_t(sign | (f.emax_enc << f.mant));
  if (a == 0) return sign;
  int e; frexpq(a, &e);
  int exp = e - 1;
  const int emin = 1 - f.bias;
  if (exp < emin) exp = emin;
  q ulp = ldexpq((q) 1, exp - f.mant);
  q n = a / ulp;
  q fl = floorq(n), rem = n - fl;
  uint64_t mi = (uint64_t) fl;
  if (rem > 0.5Q || (rem == 0.5Q && (mi & 1))) ++mi;
  if (mi >= (2ull << f.mant)) { mi >>= 1; ++exp; }
  if (exp + f.bias >= f.emax_enc) return uint16_t(sign | (f.emax_enc << f.mant)); // overflow to inf
  uint32_t enc;
  if (mi < (1ull << f.mant)) enc = (uint32_t) mi;
  else enc = (uint32_t) (((exp + f.bias) << f.mant) | (mi & ((1ull << f.mant) - 1)));
  if (((enc >> f.mant) & f.emax_enc) >= (uint32_t) f.emax_enc) enc = f.emax_enc << f.mant; // overflow to inf
  return uint16_t(sign | enc);
}

static bool isnan16(uint16_t a, Fmt f) { return ((a >> f.mant) & f.emax_enc) == f.emax_enc && (a & ((1 << f.mant) - 1)); }

int main(int argc, char** argv)
{
  FILE* in = fopen(argc > 1 ? argv[1] : "/tmp/fma16.bin", "rb");
  char tag[5] = {0};
  while (fread(tag, 1, 4, in) == 4)
  {
    size_t n; if (fread(&n, sizeof n, 1, in) != 1) break;
    std::vector<uint16_t> x(n), y(n), z(n), rh(n), rd(n);
    if (fread(x.data(), 2, n, in) != n || fread(y.data(), 2, n, in) != n || fread(z.data(), 2, n, in) != n ||
        fread(rh.data(), 2, n, in) != n || fread(rd.data(), 2, n, in) != n) break;
    Fmt f = tag[0] == 'h' ? H : B;
    size_t bad_h = 0, bad_d = 0, shown = 0, finite = 0, diff = 0;
    for (size_t i = 0; i < n; ++i)
    {
      q a = decode(x[i], f), b = decode(y[i], f), c = decode(z[i], f);
      q p = a * b; // exact
      q exact = p + c;
      // binary128 cannot hold the sum when the exponents are more than ~110 apart (bfloat16 only): keep the absorbed
      // operand as a sticky bit by moving one binary128 ulp in its direction
      if (!isnanq(exact) && !isinfq(exact))
      {
        if (exact == p && c != 0 && p != 0) exact = nextafterq(p, c > 0 ? (q) INFINITY : -(q) INFINITY);
        else if (exact == c && p != 0 && c != 0) exact = nextafterq(c, p > 0 ? (q) INFINITY : -(q) INFINITY);
      }
      uint16_t want;
      if (isnanq(exact)) want = 0x7FFF;
      else if (exact == 0)
      {
        // exact zero: -0 only if both x*y and z are -0 (round to nearest)
        bool pz = (a * b == 0), pneg = signbitq(a) != signbitq(b);
        want = (pz && c == 0 && pneg && signbitq(c)) ? 0x8000 : 0;
      }
      else want = encode(exact, f);
      bool wn = isnan16(want, f);
      bool okh = wn ? isnan16(rh[i], f) : rh[i] == want;
      bool okd = wn ? isnan16(rd[i], f) : rd[i] == want;
      finite += !wn;
      bad_h += !okh; bad_d += !okd; diff += rh[i] != rd[i] && !wn;
      if ((!okh || !okd) && shown < 8)
      {
        ++shown;
        char buf[64];
        quadmath_snprintf(buf, sizeof buf, "%.12Qg", exact);
        printf("  %s fma(%#06x, %#06x, %#06x): exact %s, correctly rounded %#06x, host %#06x%s, device %#06x%s\n", tag,
               x[i], y[i], z[i], buf, want, rh[i], okh ? "" : " WRONG", rd[i], okd ? "" : " WRONG");
      }
    }
    printf("%s: %zu triples (%zu non-NaN), host wrong %zu, device wrong %zu, host != device %zu\n", tag, n, finite, bad_h,
           bad_d, diff);
  }
}
