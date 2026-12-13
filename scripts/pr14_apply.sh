#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git checkout -q main && git checkout -q -b fix-complex-exp-ln2
git branch --show-current
F=libcudacxx/include/cuda/std/__complex/exponential_functions.h
O=/root/lab/ovl_cexp_orig
rm -rf $O; mkdir -p $O/cuda/std/__complex
git show main:$F > $O/cuda/std/__complex/exponential_functions.h
python3 - <<'EOF'
p = '/root/lab/cccl-main/libcudacxx/include/cuda/std/__complex/exponential_functions.h'
s = open(p).read()
old = "  __r_reduced = ::cuda::std::fma(-__j, -8.78318343240526554e-17, __r_reduced);\n"
new = ("  // ln2 - double(ln2), the tail of the correctly rounded __ln2() above\n"
       "  __r_reduced = ::cuda::std::fma(-__j, 2.3190468138462996e-17, __r_reduced);\n")
assert s.count(old) == 1
s = s.replace(old, new)
open(p, 'w').write(s)
print("patched")
EOF
git diff
cd /mnt/c/Users/egeme/cuda135-lab/repo
for t in main fix; do
  inc=/root/lab/cccl-main/libcudacxx/include; [ $t = main ] && inc=$O
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$inc -I/root/lab/cccl-main/libcudacxx/include src/e29/cexp_double.cu -o /tmp/cexp_$t -lquadmath && /tmp/cexp_$t > results/e29_cexp_double_$t.txt
  echo "== $t"; cat results/e29_cexp_double_$t.txt
done
