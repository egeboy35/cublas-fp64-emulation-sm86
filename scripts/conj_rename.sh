#!/bin/bash
set -e
cd /root/lab/wt-conj
G="git -c safe.directory=*"
$G fetch -q fork
echo "local=$($G rev-parse --short HEAD) fork=$($G rev-parse --short fork/fix-linalg-conj-adl)"
grep -rln "_HasADLConj" libcudacxx/ || true
F=libcudacxx/include/cuda/std/__linalg/conj_if_needed.h
sed -i 's/\b_HasADLConj\b/__has_adl_conj/g' "$F"
/root/lab/cf/bin/clang-format -i "$F"
grep -rn "_HasADLConj" libcudacxx/ || echo "no _HasADLConj left"
$G diff
bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_conj_tests.sh 2>&1 | grep -c "exit=0"
