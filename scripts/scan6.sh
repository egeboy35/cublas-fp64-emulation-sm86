#!/bin/bash
cd /root/lab/cccl-main
D="git show HEAD:docs/libcudacxx/extended_api/fp"
echo "== error bounds doc: $($D/fpmp_error_bounds.rst | wc -l) lines"
$D/fpmp_error_bounds.rst | grep -nE "^\S|list-table|^   \* - |^     - " | grep -vE "^\s*$" | cut -c1-150 | head -90
echo "== accuracy levels"
$D/fpmp.rst | grep -nE "fpmp_accuracy|accuracy::" | cut -c1-160 | head -12
ls /usr/lib/gcc/x86_64-linux-gnu/*/libquadmath* 2>/dev/null | head -3; ls /usr/lib/x86_64-linux-gnu/libquadmath* 2>/dev/null | head -2
