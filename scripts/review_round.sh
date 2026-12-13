#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
C=/mnt/c/Users/egeme/cuda135-lab/pr
TR="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka"

# 1) fma: no TwoSum for infinite or NaN sums (inf - inf raised FE_INVALID), TEST_FUNC in the test
git checkout -q fix-nvfp16-fma-host
F=libcudacxx/include/cuda/std/__cmath/fma.h
python3 - <<'EOF'
p = '/root/lab/cccl-main/libcudacxx/include/cuda/std/__cmath/fma.h'
s = open(p).read()
old = """  const double __s = __p + __z;
  // TwoSum: __s + __e == __p + __z exactly (__e is NaN for infinite or NaN operands, which then compare false)
  const double __b = __s - __p;
"""
new = """  const double __s = __p + __z;
  if (!::cuda::std::isfinite(__s))
  {
    // nothing to round, and __s - __p below would raise FE_INVALID for an infinite __s
    return __s;
  }
  // TwoSum: __s + __e == __p + __z exactly
  const double __b = __s - __p;
"""
assert s.count(old) == 1
s = s.replace(old, new)
if '#include <cuda/std/__cmath/isfinite.h>' not in s:
    s = s.replace('#include <cuda/std/__bit/bit_cast.h>', '#include <cuda/std/__bit/bit_cast.h>\n#include <cuda/std/__cmath/isfinite.h>', 1)
open(p, 'w').write(s)
print("fma patched")
EOF
/root/lab/cf/bin/clang-format -i $F
T1=libcudacxx/test/libcudacxx/std/numerics/c.math/fma_nvfp16_rounding.pass.cpp
sed -i 's/TEST_HOST_DEVICE_FUNC/TEST_FUNC/g' $T1
cat > /tmp/fe.cpp <<'EOF'
#include <cuda/std/cmath>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfenv>
#include <cstdio>
int main()
{
  const __half inf = __ushort_as_half(0x7c00), one = __float2half(1.f);
  std::feclearexcept(FE_ALL_EXCEPT);
  volatile __half r = cuda::std::fma(inf, one, one);
  const bool h = std::fetestexcept(FE_INVALID);
  const __nv_bfloat16 binf = __ushort_as_bfloat16(0x7f80), bone = __float2bfloat16(1.f);
  std::feclearexcept(FE_ALL_EXCEPT);
  volatile __nv_bfloat16 rb = cuda::std::fma(binf, bone, bone);
  const bool b = std::fetestexcept(FE_INVALID);
  printf("FE_INVALID after fma(inf, 1, 1): half %d, bf16 %d; results %g %g\n", h, b, __half2float(r), __bfloat162float(rb));
}
EOF
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -I libcudacxx/include /tmp/fe.cpp -x cu -o /tmp/fe && /tmp/fe
bash $S $T1 f17 17 | tail -1
bash $S libcudacxx/test/libcudacxx/std/numerics/c.math/fma.pass.cpp f_ex 17 | tail -1
git add --sparse $F $T1
git commit -q -m "Skip TwoSum for infinite or NaN sums in the 16-bit fma fallback

inf - inf raised FE_INVALID for fma(inf, 1, 1) on the host. Also use
TEST_FUNC in the test, as the test guideline asks.

$TR"
git log --oneline -1

# 2) TEST_FUNC in the other new tests
for pair in "fix-ilogb-subnormal:libcudacxx/test/libcudacxx/std/numerics/c.math/logb_subnormal.pass.cpp" \
            "fix-hypot3-overflow:libcudacxx/test/libcudacxx/std/numerics/c.math/hypot3_range.pass.cpp" \
            "fix-complex-div-scaling:libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops/complex_divide_range.pass.cpp"; do
  b=${pair%%:*}; t=${pair#*:}
  git checkout -q $b
  sed -i 's/TEST_HOST_DEVICE_FUNC/TEST_FUNC/g' $t
  bash $S $t tf_$b 17 | tail -1
  git add --sparse $t
  git commit -q -m "Use TEST_FUNC in the new test

$TR"
  git log --oneline -1
done
git checkout -q main
