#!/bin/bash
cd /root/lab/cccl-main || exit 1
CU=/usr/local/cuda-13.5/targets/x86_64-linux/include
grep -n -A3 'nexttoward(_Tp __x, long double __y)' /tmp/ovl2/cuda/std/__cmath/rounding_functions.h | head -5
cat > /tmp/dbg_nt.cpp <<'EOF'
#include <cuda/std/cmath>
#include <cuda/std/bit>
#include <cuda_fp16.h>
#include <cstdio>
int main(int argc, char**)
{
  __half one = __float2half((float) argc);
  printf("0x%04x\n", cuda::std::bit_cast<unsigned short>(cuda::std::nexttoward(one, 2.0L)));
}
EOF
g++ -std=c++17 -I/tmp/ovl2 -Ilibcudacxx/include -I$CU /tmp/dbg_nt.cpp -o /tmp/dbg_nt && /tmp/dbg_nt
grep -n 'test_nexttoward\|TEST_FUNC void test(const float\|int main\|test(1\|test(val\|_CCCL_HAS_LONG_DOUBLE' libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp | tail -12
sed -n '/^int main/,$p' libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp | head -20
