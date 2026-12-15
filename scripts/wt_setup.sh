#!/bin/bash
cd /root/lab/cccl-main
for b in fix-complex-div-scaling fix-ilogb-subnormal fix-hypot3-overflow fix-nvfp16-fma-host; do
  git branch -f $b fork/$b
done
git log --oneline -6 fix-complex-div-scaling
CONE="cub/cub cudax/include libcudacxx/include libcudacxx/test/support libcudacxx/test/utils libcudacxx/test/libcudacxx/std/numerics/c.math libcudacxx/test/libcudacxx/std/numerics/complex.number libcudacxx/test/libcudacxx/std/linalg thrust/thrust"
mk() { # $1 dir $2 branch
  rm -rf $1; git worktree prune
  git worktree add -q --no-checkout $1 $2
  cd $1
  git sparse-checkout set --cone $CONE
  git checkout -q $2 2>&1 | tail -2
  echo "$1: $(git branch --show-current) $(git log --oneline -1)"
  ls libcudacxx/include >/dev/null && echo ok
  cd /root/lab/cccl-main
}
mk /root/lab/wt-cdiv fix-complex-div-scaling
mk /root/lab/wt-conj fix-linalg-conj-adl
