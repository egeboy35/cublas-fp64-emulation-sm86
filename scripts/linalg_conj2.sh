#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
C=/root/lab/cccl-main
echo "== nvcc main, with thrust::complex"
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -arch=sm_86 -DWITH_THRUST -x cu -I$C/libcudacxx/include -I$C/thrust -I$C/cub $D/src/e28/linalg_conj.cpp -o /tmp/lcn 2> /tmp/lcn.log && /tmp/lcn || grep error /tmp/lcn.log | head -4 | cut -c1-260
