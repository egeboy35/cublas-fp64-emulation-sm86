#!/bin/bash
cd /root/lab/cccl-main || exit 1
git fetch -q --depth=1 origin main && git checkout -q -B main origin/main && git log -1 --format='%h %ci'
F=libcudacxx/include/cuda/__fp/fpemu_impl_cvt.h
sed -n '1240,1256p' $F; echo ----; sed -n '1460,1474p' $F
echo ---- namespaces/structure
grep -nE '^(namespace|_CCCL_BEGIN|_CCCL_END|#if|#endif)|struct|2double\(|template <int _Acc>' $F | sed -n '1,400p' | grep -nE '2double|namespace|BEGIN|END' | head -30
git ls-tree -r origin/main --name-only | grep -iE 'docs/.*(emu|fp/)' | head
