#!/bin/bash
cd /root/lab/cccl-main || exit 1
git fetch -q --depth=30 origin main && echo fetched
git log -1 --format='%H %cd %s' origin/main
echo "--- changed since 4733e10 in relevant files:"
git diff --stat 4733e10 origin/main -- libcudacxx/include/cuda/__fp/fpemu_impl_fma.h libcudacxx/include/cuda/__cmath/fast_modulo_division.h libcudacxx/include/cuda/__cmath/ 2>&1 | tail -5
git ls-tree -r --name-only origin/main | grep -iE 'mod_div|div_mod|fast_mod|modulo_div' | head
echo "--- open PRs touching these? (checked with gh on windows)"
