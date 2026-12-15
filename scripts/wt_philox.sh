#!/bin/bash
cd /root/lab/cccl-main
CONE="cub/cub cudax/include libcudacxx/include libcudacxx/test/support libcudacxx/test/utils libcudacxx/test/libcudacxx/std/random libcudacxx/test/libcudacxx/cuda/atomics"
mk() {
  rm -rf $1; git worktree prune
  git worktree add -q --no-checkout $1 $2
  cd $1; git sparse-checkout set --cone $CONE; git checkout -q $2
  echo "$1: $(git log --oneline -1)"; cd /root/lab/cccl-main
}
mk /root/lab/wt-philox fix-philox-mulhilo
mk /root/lab/wt-atomic fix-small-atomic-wrap
cd /root/lab/wt-philox
sed -n '500,515p' libcudacxx/include/cuda/std/__random/philox_engine.h
grep -n 'int main\|_CCCL_HAS_INT128\|template <\|static_assert\|TEST_' libcudacxx/test/libcudacxx/std/random/engine/philox_word_size.pass.cpp | head -40
sed -n '1,20p' /root/lab/wt-atomic/libcudacxx/test/libcudacxx/cuda/atomics/atomic_small_wrap.pass.cpp
