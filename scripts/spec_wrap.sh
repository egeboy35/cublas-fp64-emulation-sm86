#!/bin/bash
cd /root/lab/cccl-main
D="git show HEAD:docs/libcudacxx/extended_api/fp"
echo "== wrapper notes in the spec, and the line before each"
$D/fpmp_spec.rst | grep -nB1 "thin wrapper" | grep -vE "^--$" | head -4
echo "count: $($D/fpmp_spec.rst | grep -c 'thin wrapper')"
echo "== functions whose fp64mp2 is a wrapper (section heading before each note)"
$D/fpmp_spec.rst | awk '/^[A-Z][^ ].*\([a-z0-9_]+\)[ ]*$/{h=$0} /thin wrapper/{match(h,/\([a-z0-9_]+\)/); printf "%s ", substr(h,RSTART+1,RLENGTH-2)}'; echo
echo "== rendered mentions elsewhere"
for f in fpmp.rst fpmp_spec.rst fpmp_error_bounds.rst; do $D/$f | grep -nE "wrapper|double accuracy|only double|precision of .?double|evaluate.* in double|fp64 math" | grep -v "thin wrapper" | cut -c1-200 | head -5; done
