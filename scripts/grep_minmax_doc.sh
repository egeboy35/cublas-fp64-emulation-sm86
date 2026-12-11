#!/bin/bash
F=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cub/device/device_reduce.cuh
grep -n -i "fmin\|fmax\|NaN\|initial value\|not_guaranteed" $F | cut -c1-200 | head -40
echo "== main"
grep -n -i "fmin\|fmax\|NaN inputs" /root/lab/cccl-main/cub/cub/device/device_reduce.cuh | cut -c1-200 | head -20
