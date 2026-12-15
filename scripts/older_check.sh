#!/bin/bash
cd /root/lab/cccl-main
for b in fix-lcg-modulus fix-philox-mulhilo; do git branch -f $b fork/$b >/dev/null; done
echo "== lcg_modulus header lines"
git show fork/fix-lcg-modulus:libcudacxx/test/libcudacxx/std/random/engine/lcg_modulus.pass.cpp | sed -n '1,20p' | grep -n 'UNSUPPORTED\|force-tile\|seed_seq' 
echo "== atomic_small_wrap header lines"
git show fork/fix-small-atomic-wrap:libcudacxx/test/libcudacxx/cuda/atomics/atomic_small_wrap.pass.cpp | sed -n '1,25p' | grep -n 'UNSUPPORTED\|force-tile\|TEST_'
git log --oneline -3 fork/fix-small-atomic-wrap
echo "== sibling atomic tests with force-tile"
grep -rln 'UNSUPPORTED: force-tile' libcudacxx/test/libcudacxx/cuda/atomics | head -3
grep -rn -A1 'UNSUPPORTED: force-tile' libcudacxx/test/libcudacxx/cuda/atomics | head -4
echo "== philox mulhilo fallback on the fork head"
git show fork/fix-philox-mulhilo:libcudacxx/include/cuda/std/__random/philox_engine.h | grep -n -A30 '__mulhilo_fallback' | head -60
