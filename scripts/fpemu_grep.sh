#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/__fp || exit 1
grep -n "__internal_fp64emu_fma_unpacked\|__fp64emu_pack\|_pack(" fpemu_impl_fma.h | head -20
grep -rn "mantissa == 0\|\.mantissa == 0\|__mant == 0\|mantissa != 0" fpemu_impl_unpack.h fpemu_common.h fpemu_impl.h 2>/dev/null | head -20
grep -n "_CCCL_TRIVIAL_HOST_DEVICE_API.*pack" fpemu_impl_unpack.h fpemu_common.h fpemu_impl.h | head -10
