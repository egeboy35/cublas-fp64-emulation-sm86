#!/bin/bash
cd /root/lab/cccl-main
G="git -c safe.directory=*"
B=$1
$G fetch -q origin main 2>&1 | tail -2
$G fetch -q fork $B 2>&1 | tail -2
$G worktree list | grep -i "$B" || echo "no worktree for $B"
echo "== PR commits"
$G log --oneline origin/main..fork/$B
echo "== PR diff (files)"
$G diff --stat $($G merge-base origin/main fork/$B) fork/$B
echo "== PR diff (code, include only)"
$G diff $($G merge-base origin/main fork/$B) fork/$B -- libcudacxx/include | head -80
echo "== main: countl_zero sites in fpemu"
grep -rn "countl_zero" libcudacxx/include/cuda/__fp 2>/dev/null | head; $G grep -n "countl_zero" origin/main -- 'libcudacxx/include/cuda/*fpemu*' 'libcudacxx/include/cuda/__fp*' | head -20
