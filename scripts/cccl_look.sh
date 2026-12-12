#!/bin/bash
cd /root/lab/cccl-main || exit 1
ls libcudacxx/test/support | grep -iE 'force|main|harness' 
grep -rn "fma" libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/core.pass.cpp libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/accuracy.pass.cpp libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/api.pass.cpp libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/cuda_std.pass.cpp libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/mixed.pass.cpp | head -30
grep -rn "force_include\|fake_main" libcudacxx/test/utils 2>/dev/null | head -5
git ls-tree -r --name-only HEAD | grep -E 'libcudacxx/test/utils/.*(config|format)\.py' | head
