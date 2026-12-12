#!/bin/bash
cd /root/lab/cccl-main && git checkout -q main && git branch --show-current
I=libcudacxx/include/cuda
echo "== ceil_div/round_*"
for f in ceil_div round_up round_down; do grep -nE "_CCCL_API|_CCCL_ASSERT|common_type|return " $I/__cmath/$f.h | grep -v "^\s*//" | head -12; echo --; done
echo "== public conversion names (fpemu)"
grep -rhoE "\b__(double2[a-z0-9]+|[a-z0-9]+2double)(_r[nzud])?\b" $I/__fp/fpemu*.h | sort -u | tr '\n' ' '; echo
echo "== cvt builtin stems"
grep -hoE "__fp64emu_[a-z0-9_]+\(" $I/__fp/fpemu_impl_cvt.h | sed -E 's/_r[nzud]\($//; s/\($//' | sort -u | tr '\n' ' '; echo
echo "== e23 harness structure"
grep -nE "^template|^static|^__global__|^int main|fpemu_accuracy|using E|fp64emu_mid|fpemu<" /mnt/c/Users/egeme/cuda135-lab/repo/src/e23/fpemu.cu | head -30
echo "== docs on accuracy"
grep -niE "low|ulp|correctly rounded|unpacked" docs/libcudacxx/extended_api/fp/fpemu.rst 2>/dev/null | head -15 || git show HEAD:docs/libcudacxx/extended_api/fp/fpemu.rst | grep -niE "low|ulp|correctly rounded|unpacked" | head -15
