#!/bin/bash
set -e
cd /root/lab/wt-lim
G="git -c safe.directory=*"
/root/lab/cf/bin/clang-format -i libcudacxx/include/cuda/std/__limits/numeric_limits_ext.h
$G add -u
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -F - <<'EOF'
Use the standard exponent convention in numeric_limits for FP8, FP6 and FP4

min_exponent, max_exponent and min_exponent10 of __nv_fp8_e4m3,
__nv_fp8_e5m2, __nv_fp8_e8m0, __nv_fp6_e2m3, __nv_fp6_e3m2 and
__nv_fp4_e2m1 were taken from the unbiased exponent of min() and max(),
and min_exponent10 used floor, which is one less than
[numeric.limits.members] defines. __nv_fp8_e5m2 additionally had
min_exponent = -15 for a smallest normal of 2^-14. __half,
__nv_bfloat16, float and __nv_fp8_ue5m3 already follow the definition,
and so does the frexp test in exponential_functions.pass.cpp, which
expects frexp(max()) to give max_exponent and frexp(min()) to give
min_exponent.

Fixes #13251

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
EOF
$G log --oneline -1
$G diff HEAD~1 --stat
