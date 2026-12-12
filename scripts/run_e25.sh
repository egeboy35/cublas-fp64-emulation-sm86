#!/bin/bash
# run_e25.sh: E25 against CCCL main, branch/3.6.x and the CCCL 3.5.0 in CUDA 13.5
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e25
mkdir -p $B
for v in main 36 135; do
  case $v in
    main) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
    36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
    135) INC="" ;;
  esac
  /usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets $INC -o $B/rounding_$v $R/src/e25/rounding.cu 2>&1 | grep -E "error" | head -10
  echo "== $v"
  $B/rounding_$v | tee $R/results/e25_rounding_$v.txt | grep -E "FAIL|^#" | head -15
done
