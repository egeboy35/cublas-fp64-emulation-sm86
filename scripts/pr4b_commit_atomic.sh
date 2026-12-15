#!/bin/bash
TR="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka"
cd /root/lab/wt-philox
git add --sparse libcudacxx/include/cuda/std/__random/philox_engine.h libcudacxx/test/libcudacxx/std/random/engine/philox_word_size.pass.cpp
git commit -q -m "Keep philox_engine correct for word sizes above 64

The generic mulhilo truncated the operands to 64 bits, so a 128-bit
result_type gave wrong output for w = 128, which main computes right,
and for 64 < w < 128. Form the 256-bit product from four 64-bit
products. The test checks w = 128 and w = 100, n = 2 and 4, against a
big-integer implementation of [rand.eng.philox].

$TR"
git log --oneline -1
cd /root/lab/wt-atomic
T=libcudacxx/test/libcudacxx/cuda/atomics/atomic_small_wrap.pass.cpp
python3 - <<'EOF'
p = '/root/lab/wt-atomic/libcudacxx/test/libcudacxx/cuda/atomics/atomic_small_wrap.pass.cpp'
s = open(p).read()
old = "\n// 8 and 16-bit atomics keep their value in a 32-bit word."
new = ("\n// UNSUPPORTED: force-tile\n"
       "// error: calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed\n"
       "\n// 8 and 16-bit atomics keep their value in a 32-bit word.")
assert s.count(old) == 1
s = s.replace(old, new, 1)
open(p, 'w').write(s)
print("atomic test patched")
EOF
sed -n '9,16p' $T
export CCCL_ROOT=/root/lab/wt-atomic
for std in 17 20; do echo "atomic_small_wrap c++$std: $(bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh $T at_$std $std | tail -1)"; done
git add --sparse $T
git commit -q -m "Exclude the small atomic wrap test from force-tile runs

Its helpers are host/device functions, which tile code cannot call, as
in the sibling atomic tests.

$TR"
git log --oneline -1
