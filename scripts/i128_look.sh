#!/bin/bash
cd /root/lab/cccl-main
G="git -c safe.directory=*"
if [ ! -d /root/lab/wt-i128 ]; then
  $G worktree add -q -b fix-long-double-without-int128 /root/lab/wt-i128 origin/main
fi
cd /root/lab/wt-i128/libcudacxx/include
grep -rn "define _CCCL_HAS_LONG_DOUBLE\|_CCCL_HAS_LONG_DOUBLE()" cuda/std/__cccl/*.h | head
grep -rn "define _CCCL_HAS_INT128\|CCCL_DISABLE_INT128_SUPPORT" cuda/std/__cccl/*.h | head
echo "== storage.h"
sed -n '30,80p' cuda/std/__floating_point/storage.h
echo "== format of long double"
grep -rn "__fp80_x86\|__fp128" cuda/std/__floating_point/format.h | head -20
