#!/bin/bash
cd /root/lab/cccl-main
I=libcudacxx/include/cuda
grep -rhnE "(__double2int_rn|__double2float|__float2double|__int2double|__uint2double|__ll2double|__ull2double)\(" $I/__fp/fpemu.h $I/__fp/fpemu_impl*.h | grep -vE "^\s*[0-9]+:\s*//" | head -12
echo "== unpacked / accuracy types"
grep -rhoE "using fp64emu[a-z_]* *= *[^;]+;|class fpemu_unpacked|enum class fpemu_accuracy[^{]*\{[^}]*\}" $I/__fp/fpemu.h $I/__fp/fpemu_common.h | head -8
echo "== docs"
git show HEAD:docs/libcudacxx/extended_api/fp/fpemu.rst | grep -niE "low|ulp|correctly rounded|unpacked|subnormal|flush" | head -20
