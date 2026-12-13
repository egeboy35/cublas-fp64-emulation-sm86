#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git branch --show-current
O=/root/lab/ovl_cdiv_orig
mkdir -p $O/cuda/std/__cmath
git show main:libcudacxx/include/cuda/std/__cmath/exponential_functions.h > $O/cuda/std/__cmath/exponential_functions.h
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr15_patch2.py
/root/lab/cf/bin/clang-format -i libcudacxx/include/cuda/std/__cmath/exponential_functions.h
git diff --stat
cat > /tmp/sc.cpp <<'EOF'
#include <cuda/std/complex>
#include <cuda/std/cfloat>
template <class T>
constexpr bool t()
{
  // __constexpr_scalbn in constant evaluation
  static_assert(cuda::std::__constexpr_scalbn(T(1), 1) == T(2));
  static_assert(cuda::std::__constexpr_scalbn(T(1), 3) == T(8));
  static_assert(cuda::std::__constexpr_scalbn(T(1), -1) == T(0.5));
  static_assert(cuda::std::__constexpr_scalbn(T(3), -2) == T(0.75));
  static_assert(cuda::std::__constexpr_scalbn(cuda::std::numeric_limits<T>::denorm_min(), cuda::std::numeric_limits<T>::digits - cuda::std::numeric_limits<T>::min_exponent) == T(2));
  cuda::std::complex<T> lhs(-4.0, 7.5), rhs(1.5, 2.5);
  return lhs / rhs == cuda::std::complex<T>(1.5, 2.5);
}
static_assert(t<float>());
static_assert(t<double>());
int main() {}
EOF
echo "## g++ constexpr, patched:"; g++ -std=c++20 -I/root/lab/cccl-main/libcudacxx/include -c /tmp/sc.cpp -o /tmp/sc.o 2>&1 | grep -E 'error' | head -5; echo done
echo "## g++ constexpr, original scalbn:"; g++ -std=c++20 -I$O -I/root/lab/cccl-main/libcudacxx/include -c /tmp/sc.cpp -o /tmp/sc.o 2>&1 | grep -E 'error' | head -3
D=libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
for t in complex_divide_complex complex_divide_range scalar_divide_complex complex_divide_scalar; do
  echo "$t"; bash $S $D/$t.pass.cpp q17_$t 17 | tail -1; bash $S $D/$t.pass.cpp q20_$t 20 | tail -1
done
