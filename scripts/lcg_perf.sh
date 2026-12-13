#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
I="-I/root/lab/cccl-main/libcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include"
g++ -std=c++20 -O2 $I $D/src/e28/lcg_perf.cpp -o /tmp/lp && echo "== with __int128" && /tmp/lp
g++ -std=c++20 -O2 -DCCCL_DISABLE_INT128_SUPPORT $I $D/src/e28/lcg_perf.cpp -o /tmp/lp2 && echo "== without __int128" && /tmp/lp2
g++ -std=c++20 -O2 -I/root/lab/ovl_lcg $I $D/src/e28/lcg_perf.cpp -o /tmp/lp3 && echo "== old header (wrong values for the last two)" && /tmp/lp3
