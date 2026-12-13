#!/bin/bash
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_hypot3_sweep.sh
bash $S /root/lab/ovl_hypot_orig main
bash $S /root/lab/cccl-main/libcudacxx/include fix
cd /mnt/c/Users/egeme/cuda135-lab/repo
for t in main fix; do
  inc=/root/lab/cccl-main/libcudacxx/include; [ $t = main ] && inc=/root/lab/ovl_hypot_orig
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$inc -I/root/lab/cccl-main/libcudacxx/include src/e29/hypot3.cu -o /tmp/hypot3_$t -lquadmath && /tmp/hypot3_$t > results/e29_hypot3_$t.txt
  echo "== $t"; grep -E 'e-3|give inf' results/e29_hypot3_$t.txt
done
