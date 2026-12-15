#!/bin/bash
cd /root/lab/cccl-main
G="git -c safe.directory=*"
echo "shallow=$($G rev-parse --is-shallow-repository)"
for c in db0969124 465885884; do echo "=================== $c"; $G show --stat --format='%H%n%s%n%b' $c | head -20; $G show $c -- libcudacxx/include | head -70; done
echo "=================== main fma around nzeros"
$G show origin/main:libcudacxx/include/cuda/__fp/fpemu_impl_fma.h | sed -n '140,200p' | cat -n
echo "=================== rd tiny artifact on main"
$G show origin/main:libcudacxx/include/cuda/__fp/fpemu_impl_fma.h | grep -n -i "tiny\|artifact" | head
