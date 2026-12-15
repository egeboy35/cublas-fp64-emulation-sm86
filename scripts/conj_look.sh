#!/bin/bash
cd /root/lab/wt-conj || exit 1
git -c safe.directory='*' status -sb | head -3
git -c safe.directory='*' log --oneline -3
git -c safe.directory='*' fetch -q fork 2>&1 | tail -2
B=$(git -c safe.directory='*' rev-parse --abbrev-ref HEAD)
echo "branch=$B fork_head=$(git -c safe.directory='*' rev-parse --short fork/$B 2>/dev/null) local=$(git -c safe.directory='*' rev-parse --short HEAD)"
F=libcudacxx/include/cuda/std/__linalg/conj_if_needed.h
cat -n $F | sed -n '20,90p'
echo "---- NOLINT / NODEBUG examples"
grep -rn "NOLINT.*cccl-avoid-adl\|NOLINTNEXTLINE(cccl" libcudacxx/include | head -8
grep -rn "using .*_CCCL_NODEBUG\|_CCCL_NODEBUG_ALIAS" libcudacxx/include/cuda/std/__linalg | head -5
grep -rn "_CCCL_NODEBUG" libcudacxx/include/cuda/std/__cccl/*.h | head -5
