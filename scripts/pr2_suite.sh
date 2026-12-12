#!/bin/bash
# runs every fpemu unit test on the current branch (with the fix), host and device
cd /root/lab/cccl-main || exit 1
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
pass=0; fail=0
for t in libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/*.pass.cpp; do
  n=$(basename $t .pass.cpp)
  out=$(bash $S/cccl_test.sh $t suite_$n 17 2>&1)
  if echo "$out" | grep -q "^exit=0" && echo "$out" | grep -q "Testing on device"; then
    pass=$((pass+1)); echo "ok   $n"
  else
    fail=$((fail+1)); echo "FAIL $n"; echo "$out" | tail -5
  fi
done
echo "# fpemu unit tests with the fix: $pass passed, $fail failed"
