#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda
grep -rn '__fp_get_exp\|__fp_exp_min\|FP_SUBNORMAL\|__fp_set_exp' --include=*.h . | grep -v '__floating_point/' | cut -c1-180
echo ===
ls std/__cmath/
