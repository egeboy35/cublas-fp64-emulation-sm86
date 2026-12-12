#!/bin/bash
cd /root/lab/cccl-main
grep -rn "NVVM_LATEST_TARGET" libcudacxx/include | grep -v "__cmath/remainder.h:233" | cut -c1-200 | head -6
git fetch -q --depth=40 origin main && git log -1 --format='origin/main now: %h %cd %s' origin/main
git grep -n "NVVM_LATEST_TARGET" origin/main -- libcudacxx/include | cut -c1-200 | head -8
echo "== minimal: only #include <cuda/std/cmath>, default nvcc dialect"
printf '#include <cuda/std/cmath>\nint main() { return 0; }\n' > /tmp/inc_only.cu
for a in sm_86 sm_100 sm_120; do
  n=$(/usr/local/cuda-13.5/bin/nvcc -arch=$a -I/root/lab/cccl-main/libcudacxx/include -o /tmp/inc_only /tmp/inc_only.cu 2>&1 | grep -c "error")
  echo "$a: $n errors"
done
/usr/local/cuda-13.5/bin/nvcc -arch=sm_100 -I/root/lab/cccl-main/libcudacxx/include -o /tmp/inc_only /tmp/inc_only.cu 2>&1 | grep error | head -3 | cut -c1-200
