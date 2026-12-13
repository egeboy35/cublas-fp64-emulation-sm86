#!/bin/bash
# PR 13250 review round: even-modulus predicate, force-tile, no-int128 fallback, perf
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git checkout -q fix-lcg-modulus || exit 1
git log --oneline -1
T=libcudacxx/test/libcudacxx/std/random/engine/lcg_modulus.pass.cpp
F=libcudacxx/include/cuda/std/__random/linear_congruential_engine.h
# show the even-modulus problem with the current branch before the predicate fix
cat > /tmp/even.cpp <<'EOF'
#include <cuda/std/random>
#include <cstdio>
int main()
{
  cuda::std::linear_congruential_engine<cuda::std::uint64_t, 2, 0, 9223372036854775810ull> e(9223372036854775809ull), f = e;
  unsigned long long x = e();
  f.discard(1);
  unsigned long long y = (unsigned long long) f();
  cuda::std::linear_congruential_engine<cuda::std::uint64_t, 2, 0, 9223372036854775810ull> g(9223372036854775809ull);
  g.discard(1);
  printf("operator() %llu, exact 9223372036854775808; discard(1) state check: %s\n", x, (e == g) ? "same" : "differs");
  (void) y;
}
EOF
g++ -std=c++20 -O2 -Ilibcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include /tmp/even.cpp -o /tmp/even && echo "before: $(/tmp/even)"
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr7b_patch.py
/root/lab/cf/bin/clang-format -i $F $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/lcg_modulus.pass.cpp
g++ -std=c++20 -O2 -Ilibcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include /tmp/even.cpp -o /tmp/even && echo "after:  $(/tmp/even)"
git diff --stat
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T lcgm17 17
bash $S $T lcgm20 20
echo "## no __int128 (CCCL_DISABLE_INT128_SUPPORT), host and device"
NVCC=/usr/local/cuda-13.5/bin/nvcc
$NVCC -std=c++17 -arch=sm_86 -DCCCL_DISABLE_INT128_SUPPORT -x cu -Ilibcudacxx/include -Ilibcudacxx/test/support \
  -include libcudacxx/test/libcudacxx/force_include.h --extended-lambda $T -o /tmp/lcg_noi128 2>&1 | grep -E 'error' | head
/tmp/lcg_noi128 2>&1 | grep -v seed: | tail -3; echo "exit=${PIPESTATUS[0]}"
