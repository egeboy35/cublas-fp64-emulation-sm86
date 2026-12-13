#!/bin/bash
# discard carry check against the ORIGINAL main header, and show 3.6's discard
cd /root/lab
O=/root/lab/ovl_philox
D=/mnt/c/Users/egeme/cuda135-lab/repo
g++ -std=c++20 -O2 -I$O -I/root/lab/cccl-main/libcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include \
  $D/src/e28/philox_discard_min.cpp -o /root/lab/build/e28/pdm_orig && /root/lab/build/e28/pdm_orig | tail -3
grep -n -A30 'void discard(unsigned long long' cccl-36/libcudacxx/include/cuda/std/__random/philox_engine.h | head -40
grep -n -A8 'void set_counter' cccl-main/libcudacxx/include/cuda/std/__random/philox_engine.h | head -14
