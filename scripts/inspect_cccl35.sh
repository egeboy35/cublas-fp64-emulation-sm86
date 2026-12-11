#!/bin/bash
# Inspect the installed CCCL 3.5 headers for DeviceBatchedTopK and the tuning API
INC=$(dirname $(find /usr/local/cuda-13.5/ -path "*cub/cub.cuh" 2>/dev/null | head -1))/..
INC=$(realpath $INC); echo "INC=$INC"
D=$INC/cub/device
echo "== topk files"; ls $D | grep -i topk; ls $D/dispatch | grep -i topk; ls $D/dispatch/tuning 2>/dev/null | grep -i topk
ls $INC/cub/agent | grep -i topk; ls $INC/cub/block | grep -i topk
echo "== asserts/errors"
grep -n "static_assert\|cudaErrorNotSupported\|CUB_DISABLE_TOPK_UNSUPPORTED_ARCH_ASSERT\|48\|8192\|4096" $D/device_batched_topk.cuh $D/dispatch/*batched_topk* $D/dispatch/tuning/*batched_topk* 2>/dev/null | cut -c1-240 | head -60
echo "== policy structs"
grep -rn "^struct [A-Za-z]*Policy$\|^struct [A-Za-z]*Policy {" $D/dispatch/tuning/ 2>/dev/null | cut -c1-200 | head -40
grep -rln "tune(" $INC/cuda/__execution 2>/dev/null
ls $INC/cuda/__execution/
