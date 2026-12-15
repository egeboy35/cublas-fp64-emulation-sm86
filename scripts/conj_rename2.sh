#!/bin/bash
set -e
cd /root/lab/wt-conj
G="git -c safe.directory=*"
F2=libcudacxx/include/cuda/std/__linalg/conjugated.h
sed -i 's/\b_HasADLConj\b/__has_adl_conj/g' "$F2"
/root/lab/cf/bin/clang-format -i "$F2"
grep -rn "_HasADLConj" libcudacxx/ || echo "no _HasADLConj left"
$G diff --stat
bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_conj_tests.sh 2>&1 | grep -E "exit=|error" | sort | uniq -c
