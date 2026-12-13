// Statistical check of cuda::std distributions: chi-square against the exact pmf for discrete ones, mean and
// variance z-scores for continuous ones. Engine: cuda::std::philox4x64 (output checked against the standard).
// Anything with |z| > 6 or a chi-square p-value below 1e-9 is reported as SUSPECT.
#include <cuda/std/random>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

using u64 = unsigned long long;
using ld = long double;
int suspects = 0;

// upper regularized gamma Q(a, x) for the chi-square p-value
static ld gammq(ld a, ld x)
{
  if (x <= 0) return 1;
  if (x < a + 1)
  {
    ld sum = 1 / a, del = sum, ap = a;
    for (int n = 0; n < 100000; ++n) { ap += 1; del *= x / ap; sum += del; if (fabsl(del) < fabsl(sum) * 1e-18L) break; }
    return 1 - sum * expl(-x + a * logl(x) - lgammal(a));
  }
  ld b = x + 1 - a, c = 1 / 1e-300L, d = 1 / b, h = d;
  for (int i = 1; i < 100000; ++i)
  {
    ld an = -i * (i - a); b += 2; d = an * d + b; if (fabsl(d) < 1e-300L) d = 1e-300L; c = b + an / c; if (fabsl(c) < 1e-300L) c = 1e-300L;
    d = 1 / d; ld del = d * c; h *= del; if (fabsl(del - 1) < 1e-18L) break;
  }
  return expl(-x + a * logl(x) - lgammal(a)) * h;
}

// chi-square of observed counts vs pmf; bins with expected < 20 are merged into tails
template <class Pmf>
void chi2(const char* name, const std::map<long long, u64>& obs, u64 n, Pmf pmf, long long lo, long long hi)
{
  std::vector<ld> e; std::vector<ld> o;
  ld acc_e = 0, acc_o = 0, tot_e = 0;
  for (long long k = lo; k <= hi; ++k)
  {
    ld p = pmf(k); acc_e += p * n; tot_e += p;
    auto it = obs.find(k); acc_o += it == obs.end() ? 0 : it->second;
    if (acc_e >= 20) { e.push_back(acc_e); o.push_back(acc_o); acc_e = 0; acc_o = 0; }
  }
  // remaining tail mass beyond hi and below lo
  u64 inside = 0; for (auto& kv : obs) if (kv.first >= lo && kv.first <= hi) inside += kv.second;
  acc_o += (ld) (n - inside); acc_e += (1 - tot_e) * n;
  if (!e.empty()) { e.back() += acc_e; o.back() += acc_o; }
  ld x2 = 0; for (size_t i = 0; i < e.size(); ++i) x2 += (o[i] - e[i]) * (o[i] - e[i]) / e[i];
  int dof = (int) e.size() - 1;
  ld p = dof > 0 ? gammq(dof / 2.0L, x2 / 2) : 1;
  bool bad = p < 1e-9L;
  suspects += bad;
  printf("%-7s %-44s chi2 %12.1Lf dof %5d p %.3Le\n", bad ? "SUSPECT" : "ok", name, x2, dof, p);
  fflush(stdout);
}

static ld lchoose(ld n, ld k) { return lgammal(n + 1) - lgammal(k + 1) - lgammal(n - k + 1); }

template <class D>
std::map<long long, u64> sample(D d, u64 n, u64 seed, long long* minv = nullptr)
{
  cuda::std::philox4x64 e(seed);
  std::map<long long, u64> m;
  long long mn = LLONG_MAX;
  for (u64 i = 0; i < n; ++i) { long long v = (long long) d(e); ++m[v]; if (v < mn) mn = v; }
  if (minv) *minv = mn;
  return m;
}

void binom(long long t, double p, u64 n)
{
  char name[128]; snprintf(name, sizeof name, "binomial<long long>(%lld, %g)", t, p);
  long long mn; auto m = sample(cuda::std::binomial_distribution<long long>(t, p), n, 11, &mn);
  if (mn < 0) { printf("SUSPECT %-44s negative value %lld\n", name, mn); ++suspects; return; }
  ld mean = t * (ld) p, sd = sqrtl(t * (ld) p * (1 - p));
  long long lo = (long long) fmaxl(0, mean - 12 * sd - 5), hi = (long long) fminl(t, mean + 12 * sd + 5);
  chi2(name, m, n, [=](long long k) { return (k < 0 || k > t) ? 0.0L : expl(lchoose(t, k) + k * logl(p) + (t - k) * log1pl(-(ld) p)); }, lo, hi);
}

void poisson(double mu, u64 n)
{
  char name[128]; snprintf(name, sizeof name, "poisson<long long>(%g)", mu);
  long long mn; auto m = sample(cuda::std::poisson_distribution<long long>(mu), n, 12, &mn);
  if (mn < 0) { printf("SUSPECT %-44s negative value %lld\n", name, mn); ++suspects; return; }
  ld sd = sqrtl(mu);
  long long lo = (long long) fmaxl(0, mu - 12 * sd - 5), hi = (long long) (mu + 12 * sd + 5);
  chi2(name, m, n, [=](long long k) { return k < 0 ? 0.0L : expl(k * logl(mu) - mu - lgammal(k + 1.0L)); }, lo, hi);
}

void geometric(double p, u64 n)
{
  char name[128]; snprintf(name, sizeof name, "geometric<long long>(%g)", p);
  long long mn; auto m = sample(cuda::std::geometric_distribution<long long>(p), n, 13, &mn);
  if (mn < 0) { printf("SUSPECT %-44s negative value %lld\n", name, mn); ++suspects; return; }
  ld mean = (1 - p) / p, sd = sqrtl((1 - p)) / p;
  chi2(name, m, n, [=](long long k) { return k < 0 ? 0.0L : expl(k * log1pl(-(ld) p) + logl(p)); }, 0, (long long) (mean + 14 * sd + 5));
}

void negbin(long long k, double p, u64 n)
{
  char name[128]; snprintf(name, sizeof name, "negative_binomial<long long>(%lld, %g)", k, p);
  long long mn; auto m = sample(cuda::std::negative_binomial_distribution<long long>(k, p), n, 14, &mn);
  if (mn < 0) { printf("SUSPECT %-44s negative value %lld\n", name, mn); ++suspects; return; }
  ld mean = k * (1 - p) / p, sd = sqrtl(k * (1 - p)) / p;
  chi2(name, m, n, [=](long long x) { return x < 0 ? 0.0L : expl(lgammal(x + k + 0.0L) - lgammal(k + 0.0L) - lgammal(x + 1.0L) + k * logl(p) + x * log1pl(-(ld) p)); }, 0, (long long) (mean + 14 * sd + 5));
}

template <class D>
void moments(const char* name, D d, ld mean, ld var, u64 n)
{
  cuda::std::philox4x64 e(21);
  ld s = 0, s2 = 0, s4 = 0; u64 nonfinite = 0;
  for (u64 i = 0; i < n; ++i) { ld v = d(e); if (!std::isfinite((double) v)) { ++nonfinite; continue; } ld x = v - mean; s += x; s2 += x * x; s4 += x * x * x * x; }
  u64 m = n - nonfinite;
  ld sm = s / m, sv = s2 / m - sm * sm;
  ld zmean = sm / sqrtl(var / m);
  ld m4 = s4 / m; ld var_of_var = (m4 - var * var) / m; ld zvar = (sv - var) / sqrtl(var_of_var > 0 ? var_of_var : var * var * 2 / m);
  bool bad = fabsl(zmean) > 6 || fabsl(zvar) > 6;
  suspects += bad;
  printf("%-7s %-44s mean %+.6Le (z %+6.2Lf)  var %.6Le vs %.6Le (z %+6.2Lf)%s\n", bad ? "SUSPECT" : "ok", name, sm + mean, zmean, sv, var, zvar, nonfinite ? "  NON-FINITE" : "");
  fflush(stdout);
}

int main()
{
  const u64 N = 4000000;
  // discrete
  // binomial below this point was done in the first run (all ok); large t * p * (1 - p) costs O(sd) per draw
  binom(1ll << 31, 0.5, N / 40); binom(5000000000ll, 0.3, N / 40);
  poisson(1e-6, N); poisson(0.1, N); poisson(1, N); poisson(9.9, N); poisson(10, N); poisson(10.1, N); poisson(12, N);
  poisson(100, N); poisson(1e4, N); poisson(1e8, N / 10); poisson(3e9, N / 40); poisson(1e13, N / 40);
  geometric(0.999, N); geometric(0.5, N); geometric(0.1, N); geometric(1e-3, N); geometric(1e-7, N);
  negbin(1, 0.5, N); negbin(5, 0.3, N); negbin(100, 0.9, N); negbin(3, 0.01, N); negbin(1000, 0.5, N);
  // continuous: mean and variance
  moments("normal<double>(3, 2)", cuda::std::normal_distribution<double>(3, 2), 3, 4, N);
  moments("normal<float>(0, 1)", cuda::std::normal_distribution<float>(0, 1), 0, 1, N);
  moments("lognormal<double>(0, 0.5)", cuda::std::lognormal_distribution<double>(0, 0.5), expl(0.125L), (expl(0.25L) - 1) * expl(0.25L), N);
  const double alphas[] = {1e-3, 0.1, 0.5, 1, 1.5, 2.5, 10, 1e3, 1e6};
  for (double a : alphas)
  {
    char nm[64]; snprintf(nm, sizeof nm, "gamma<double>(%g, 2)", a);
    moments(nm, cuda::std::gamma_distribution<double>(a, 2), 2 * (ld) a, 4 * (ld) a, N);
  }
  moments("gamma<float>(0.5, 1)", cuda::std::gamma_distribution<float>(0.5f, 1.0f), 0.5, 0.5, N);
  moments("exponential<double>(3)", cuda::std::exponential_distribution<double>(3), 1.0L / 3, 1.0L / 9, N);
  moments("weibull<double>(2, 3)", cuda::std::weibull_distribution<double>(2, 3), 3 * tgammal(1.5L), 9 * (tgammal(2.0L) - tgammal(1.5L) * tgammal(1.5L)), N);
  moments("weibull<double>(0.7, 1)", cuda::std::weibull_distribution<double>(0.7, 1), tgammal(1 + 1 / 0.7L), tgammal(1 + 2 / 0.7L) - tgammal(1 + 1 / 0.7L) * tgammal(1 + 1 / 0.7L), N);
  moments("extreme_value<double>(1, 2)", cuda::std::extreme_value_distribution<double>(1, 2), 1 + 2 * 0.57721566490153286061L, 4 * 3.14159265358979323846L * 3.14159265358979323846L / 6, N);
  moments("chi_squared<double>(3)", cuda::std::chi_squared_distribution<double>(3), 3, 6, N);
  moments("chi_squared<double>(0.5)", cuda::std::chi_squared_distribution<double>(0.5), 0.5, 1, N);
  moments("student_t<double>(10)", cuda::std::student_t_distribution<double>(10), 0, 10.0L / 8, N);
  moments("student_t<double>(5.5)", cuda::std::student_t_distribution<double>(5.5), 0, 5.5L / 3.5L, N);
  moments("fisher_f<double>(5, 20)", cuda::std::fisher_f_distribution<double>(5, 20), 20.0L / 18, 2 * 400.0L * 23 / (5 * 18 * 18 * 16), N);
  moments("uniform_real<double>(-2, 5)", cuda::std::uniform_real_distribution<double>(-2, 5), 1.5, 49.0L / 12, N);
  printf("%d suspects\n", suspects);
}
