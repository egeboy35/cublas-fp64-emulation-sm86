#!/bin/bash
export GIT_NO_LAZY_FETCH=1
D=/mnt/c/Users/egeme/cuda135-lab/repo
C=/root/lab/cccl-main
echo "== nvcc sm_100 (compile only), main headers"
/usr/local/cuda-13.5/bin/nvcc -arch=sm_100 -I$C/libcudacxx/include -c $D/src/e28/f128_host_pass.cu -o /tmp/f128c.o > /tmp/f128c.log 2>&1; echo "nvcc exit=$?"; grep -m2 error /tmp/f128c.log
echo "== nvcc sm_86 + sm_100, main headers"
/usr/local/cuda-13.5/bin/nvcc -gencode arch=compute_86,code=sm_86 -gencode arch=compute_100,code=sm_100 -I$C/libcudacxx/include -c $D/src/e28/f128_host_pass.cu -o /tmp/f128d.o > /tmp/f128d.log 2>&1; echo "nvcc exit=$?"; grep -m1 error /tmp/f128d.log
echo "== g++ -std=gnu++17, main headers"
g++ -x c++ -std=gnu++17 -I$C/libcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e28/f128_host_pass.cu -o /tmp/f128g 2>&1 | grep error | head -3; /tmp/f128g
echo "== g++ -std=gnu++17, 3.6 headers"
g++ -x c++ -std=gnu++17 -I/root/lab/cccl-36/libcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e28/f128_host_pass.cu -o /tmp/f128h 2>&1 | grep error | head -3; /tmp/f128h
