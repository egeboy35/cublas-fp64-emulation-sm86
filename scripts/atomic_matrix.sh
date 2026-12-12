#!/bin/bash
# usage: atomic_matrix.sh <main|36|135>
D=/mnt/c/Users/egeme/cuda135-lab/repo
T=${1:-main}
case $T in
  135) INC="" ;;
  36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
  *) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
esac
B=/root/lab/build/e27/atomic_small2_$T
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets $INC $D/src/e27/atomic_small2.cu -o $B 2>&1 | grep error | head -5
TN=(int8 uint8 int16 uint16 char); KN=("std::atomic" "cuda::atomic" "std::atomic_ref" "cuda::atomic_ref")
SN=("load after 127+1" "strong CAS after 127+1" "fetch_max after 127+1" "fetch_min after 127+1" "fetch_max after -128-1" "weak CAS x2 after 127+1" "strong CAS after 100+100")
for t in 0 1 2 3 4; do
  for k in 0 1 2 3; do
    for s in 0 1 2 3 4 5 6; do
      r=$(timeout 5 $B $t $k $s 2>&1); c=$?
      [ $c -eq 124 ] && r="HANG (killed after 5 s)"
      case "$r" in ok*|n/a*) ;; *) printf '%-6s %-16s %-26s %s\n' "${TN[$t]}" "${KN[$k]}" "${SN[$s]}" "$r";; esac
    done
  done
done
echo "== device, non-CAS steps"
for t in 0 1 2 3 4; do for k in 0 1 2 3; do printf '%-6s %-16s ' "${TN[$t]}" "${KN[$k]}"; timeout 20 $B dev $t $k; done; done
