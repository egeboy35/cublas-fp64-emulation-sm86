#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda
grep -n '_CCCL_ASSERT\|//!' __cmath/*.h __numeric/*.h | grep -v sincos | cut -c1-220
echo ====
grep -nE 'API.*(ceil_div|round_up|round_down)\(' __cmath/ceil_div.h __cmath/round_up.h __cmath/round_down.h
grep -nE 'class fast_mod_div|API.*operator|API.*fast_mod_div\(|friend' __cmath/fast_modulo_division.h
echo ==== docs
ls /root/lab/cccl-main/docs/libcudacxx/extended_api/math 2>/dev/null | head; ls /root/lab/cccl-main/docs 2>/dev/null | head -3
