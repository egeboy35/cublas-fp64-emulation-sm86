#!/bin/bash
cd /root/lab/cccl-main
G="git -c safe.directory=*"
$G grep -n "CCCL_DISABLE_INT128_SUPPORT\|CCCL_DISABLE_LONG_DOUBLE" origin/main -- libcudacxx/test libcudacxx/cmake cmake docs ci .github 2>/dev/null | head -20
echo "== test dirs"
$G ls-tree --name-only origin/main libcudacxx/test/
echo "== host-only header test cmake"
$G grep -n "host_only\|HOST_ONLY" origin/main -- libcudacxx/test/CMakeLists.txt libcudacxx/test/*/CMakeLists.txt | head -20
