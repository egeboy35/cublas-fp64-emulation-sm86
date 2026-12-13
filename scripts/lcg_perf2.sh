#!/bin/bash
# same benchmark through nvcc (host code), where long double is not used, so CCCL_DISABLE_INT128_SUPPORT compiles
D=/mnt/c/Users/egeme/cuda135-lab/repo
NV=/usr/local/cuda-13.5/bin/nvcc
I="-I/root/lab/cccl-main/libcudacxx/include"
$NV -std=c++20 -O2 -arch=sm_86 -x cu $I $D/src/e28/lcg_perf.cpp -o /tmp/lpn && echo "== nvcc host, with __int128" && /tmp/lpn
$NV -std=c++20 -O2 -arch=sm_86 -x cu -DCCCL_DISABLE_INT128_SUPPORT $I $D/src/e28/lcg_perf.cpp -o /tmp/lpn2 && echo "== nvcc host, CCCL_DISABLE_INT128_SUPPORT" && /tmp/lpn2
echo "== minimal: g++ host-only, CCCL_DISABLE_INT128_SUPPORT, include <cuda/std/cmath>"
echo '#include <cuda/std/cmath>
int main() { return (int) cuda::std::fabs(-1.0); }' > /tmp/cm.cpp
for t in main 36; do
  case $t in 36) J=/root/lab/cccl-36/libcudacxx/include ;; *) J=/root/lab/cccl-main/libcudacxx/include ;; esac
  g++ -std=c++17 -DCCCL_DISABLE_INT128_SUPPORT -I$J -I/usr/local/cuda-13.5/targets/x86_64-linux/include /tmp/cm.cpp -o /tmp/cm 2>/tmp/cm.log && echo "$t: ok" || { echo "$t: $(grep -c 'error' /tmp/cm.log) errors, first:"; grep -m1 'error' /tmp/cm.log | cut -c1-200; }
done
g++ -std=c++17 -DCCCL_DISABLE_INT128_SUPPORT -I/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl -I/usr/local/cuda-13.5/targets/x86_64-linux/include /tmp/cm.cpp -o /tmp/cm 2>/tmp/cm.log && echo "13.5: ok" || { echo "13.5: $(grep -c 'error' /tmp/cm.log) errors"; }
