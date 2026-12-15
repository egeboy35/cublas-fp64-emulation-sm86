#!/bin/bash
# Step A: new test against plain main (expected to fail), Step B: cherry-pick the fix and rerun.
R=/mnt/c/Users/egeme/cuda135-lab/repo
cd /root/lab/wt-fma
G="git -c safe.directory=*"
T=libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
python3 $R/scripts/patch_fma_test.py /tmp/fma_product_error.pass.cpp /tmp/fma_new.pass.cpp
export CCCL_ROOT=/root/lab/wt-fma
mkdir -p /root/lab/fmatest
cp /tmp/fma_new.pass.cpp /root/lab/fmatest/fma_new.pass.cpp
echo "##### A: new test on main (no fix)"
bash $R/scripts/cccl_test.sh /root/lab/fmatest/fma_new.pass.cpp fma_main 20 2>&1 | tail -4

echo "##### B: cherry-pick"
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" cherry-pick db0969124 2>&1 | tail -3 || true
$G status --short | head
python3 - <<'EOF'
p = "libcudacxx/include/cuda/__fp/fpemu_impl_fma.h"
s = open(p).read()
import re
# drop conflict markers: keep main's side ("HEAD"), then fix the line
if "<<<<<<<" in s:
    s = re.sub(r"<<<<<<< [^\n]*\n(.*?)=======\n.*?>>>>>>> [^\n]*\n", r"\1", s, flags=re.S)
old = """  int __nzeros        = (__hi == 0) ? (::cuda::std::countl_zero((uint64_t) (__lo + 64)))
                                    : (::cuda::std::countl_zero((uint64_t) (__hi << 1)));
"""
new = """  // __nzeros is the 128-bit leading zero count minus one: countl_zero(__hi << 1) for a nonzero upper word,
  // (64 + countl_zero(__lo)) - 1 when the upper word is zero
  int __nzeros = (__hi == 0) ? (::cuda::std::countl_zero(__lo) + 63)
                             : (::cuda::std::countl_zero((uint64_t) (__hi << 1)));
"""
assert s.count(old) == 1
s = s.replace(old, new)
open(p, "w").write(s)
print("header fixed")
EOF
/root/lab/cf/bin/clang-format -i libcudacxx/include/cuda/__fp/fpemu_impl_fma.h
$G add libcudacxx/include/cuda/__fp/fpemu_impl_fma.h $T
GIT_EDITOR=true $G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" cherry-pick --continue 2>&1 | tail -2
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" cherry-pick 465885884 2>&1 | tail -2
$G log --oneline -3
$G diff origin/main --stat
$G diff origin/main -- libcudacxx/include
