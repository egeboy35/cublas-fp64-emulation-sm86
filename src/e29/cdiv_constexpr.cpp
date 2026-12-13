#include <cuda/std/complex>
constexpr bool t()
{
  cuda::std::complex<float> lhs(-4.0f, 7.5f), rhs(1.5f, 2.5f);
  return lhs / rhs == cuda::std::complex<float>(1.5f, 2.5f);
}
static_assert(t());
int main() {}
