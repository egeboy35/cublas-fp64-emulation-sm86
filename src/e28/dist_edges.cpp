// cuda::std distributions fed by generators stuck at min or max (what generate_canonical returns 0.0 or 1.0 for),
// next to libstdc++ fed by the same generators, plus non-finite counts with philox4x32 over many draws.
#include <cuda/std/random>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <functional>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>

using u64 = unsigned long long;

// run f in a child; returns its printed text, or "timeout"/"signal"
void isolated(const char* name, std::function<void(char*)> f, int seconds = 20)
{
  int fd[2]; if (pipe(fd)) return;
  pid_t p = fork();
  if (p == 0)
  {
    close(fd[0]); alarm(seconds);
    char msg[512] = "";
    f(msg);
    if (write(fd[1], msg, strlen(msg))) {}
    _exit(0);
  }
  close(fd[1]);
  char buf[600] = {0}; if (read(fd[0], buf, sizeof(buf) - 1) < 0) {} close(fd[0]);
  int st; waitpid(p, &st, 0);
  if (WIFSIGNALED(st)) printf("%-44s %s\n", name, WTERMSIG(st) == SIGALRM ? "(loops: generator is constant)" : strsignal(WTERMSIG(st)));
  else printf("%-44s %s\n", name, buf);
  fflush(stdout);
}

struct MaxGen { using result_type = uint32_t; static constexpr uint32_t min() { return 0; } static constexpr uint32_t max() { return 0xFFFFFFFFu; } uint32_t operator()() { return max(); } };
struct MinGen { using result_type = uint32_t; static constexpr uint32_t min() { return 0; } static constexpr uint32_t max() { return 0xFFFFFFFFu; } uint32_t operator()() { return 0; } };

template <class T> const char* fmt(T v, char* b) { snprintf(b, 64, "%.9g", (double) v); return b; }

#define EDGE(NAME, CU, STD)                                                                     \
  isolated(NAME, [](char* msg) {                                                               \
    char a[64], b[64], c[64], d[64];                                                           \
    { MaxGen g; CU dc; STD ds; MaxGen h; auto x = dc(g); auto y = ds(h);                       \
      MinGen g2; CU dc2; STD ds2; MinGen h2; auto x2 = dc2(g2); auto y2 = ds2(h2);             \
      snprintf(msg, 500, "max: cuda %-14s std %-14s | min: cuda %-14s std %-14s",              \
               fmt(x, a), fmt(y, b), fmt(x2, c), fmt(y2, d)); }                                \
  });

template <class D> void count_nonfinite(const char* name, D d, u64 n)
{
  isolated(name, [=](char* msg) mutable {
    cuda::std::philox4x32 e(7);
    u64 bad = 0;
    for (u64 k = 0; k < n; ++k) { auto v = d(e); bad += !std::isfinite((double) v); }
    snprintf(msg, 500, "%llu non-finite in %llu draws", bad, n);
  }, 600);
}

int main()
{
  printf("== generator stuck at max / at min (cuda::std vs libstdc++)\n");
  EDGE("exponential<float>(1)", cuda::std::exponential_distribution<float>, std::exponential_distribution<float>)
  EDGE("exponential<double>(1)", cuda::std::exponential_distribution<double>, std::exponential_distribution<double>)
  EDGE("weibull<float>(1,1)", cuda::std::weibull_distribution<float>, std::weibull_distribution<float>)
  EDGE("weibull<double>(2,1)", cuda::std::weibull_distribution<double>, std::weibull_distribution<double>)
  EDGE("extreme_value<float>", cuda::std::extreme_value_distribution<float>, std::extreme_value_distribution<float>)
  EDGE("extreme_value<double>", cuda::std::extreme_value_distribution<double>, std::extreme_value_distribution<double>)
  EDGE("cauchy<float>", cuda::std::cauchy_distribution<float>, std::cauchy_distribution<float>)
  EDGE("cauchy<double>", cuda::std::cauchy_distribution<double>, std::cauchy_distribution<double>)
  EDGE("normal<float>", cuda::std::normal_distribution<float>, std::normal_distribution<float>)
  EDGE("lognormal<float>", cuda::std::lognormal_distribution<float>, std::lognormal_distribution<float>)
  EDGE("gamma<float>(1)", cuda::std::gamma_distribution<float>, std::gamma_distribution<float>)
  EDGE("chi_squared<float>(1)", cuda::std::chi_squared_distribution<float>, std::chi_squared_distribution<float>)
  EDGE("student_t<float>(1)", cuda::std::student_t_distribution<float>, std::student_t_distribution<float>)
  EDGE("fisher_f<float>(1,1)", cuda::std::fisher_f_distribution<float>, std::fisher_f_distribution<float>)
  EDGE("geometric<int>(0.5)", cuda::std::geometric_distribution<int>, std::geometric_distribution<int>)
  EDGE("poisson<int>(4)", cuda::std::poisson_distribution<int>, std::poisson_distribution<int>)
  EDGE("poisson<int>(1000)", cuda::std::poisson_distribution<int>, std::poisson_distribution<int>)
  EDGE("negative_binomial<int>(1,0.5)", cuda::std::negative_binomial_distribution<int>, std::negative_binomial_distribution<int>)
  EDGE("uniform_real<float>(0,1)", cuda::std::uniform_real_distribution<float>, std::uniform_real_distribution<float>)

  printf("== philox4x32(7), non-finite results\n");
  const u64 N = 1ull << 28;
  count_nonfinite("exponential<float>(1)", cuda::std::exponential_distribution<float>(1.0f), N);
  count_nonfinite("weibull<float>(1,1)", cuda::std::weibull_distribution<float>(1.0f, 1.0f), N);
  count_nonfinite("extreme_value<float>(0,1)", cuda::std::extreme_value_distribution<float>(0.0f, 1.0f), N);
  count_nonfinite("cauchy<float>(0,1)", cuda::std::cauchy_distribution<float>(0.0f, 1.0f), N);
  count_nonfinite("normal<float>(0,1)", cuda::std::normal_distribution<float>(0.0f, 1.0f), N);
  count_nonfinite("lognormal<float>(0,1)", cuda::std::lognormal_distribution<float>(0.0f, 1.0f), N);
  count_nonfinite("gamma<float>(0.5)", cuda::std::gamma_distribution<float>(0.5f), N / 4);
  count_nonfinite("gamma<float>(1)", cuda::std::gamma_distribution<float>(1.0f), N / 4);
  count_nonfinite("gamma<float>(3)", cuda::std::gamma_distribution<float>(3.0f), N / 4);
  count_nonfinite("student_t<float>(1)", cuda::std::student_t_distribution<float>(1.0f), N / 4);
  count_nonfinite("fisher_f<float>(1,1)", cuda::std::fisher_f_distribution<float>(1.0f, 1.0f), N / 4);
}
