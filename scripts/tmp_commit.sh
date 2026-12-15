set -e
cd /root/lab/wt-cdiv
git diff --stat
git add --sparse libcudacxx/include/cuda/std/__complex/complex.h libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops/complex_divide_range.pass.cpp
git -c user.name="Egemen Tuncarslan" -c user.email=egementuncarslan@hotmail.com commit -q -F - <<'EOF'
Divide directly by a divisor with one zero component in complex division

Scaling the dividend into the top binades flushes a small second component
of a large one: complex<float>(3e38f, 0x1p-149f) / complex<float>(1, 0)
had an imaginary part of 0, and (2^1023, 2^-1074) / (2^-1022, 0) one of 0
instead of 2^-52. With FLT_MAX as the large component the division is not
a constant expression ("floating-point error"). main gets these right.

A finite divisor with exactly one zero component now divides each part of
a finite dividend directly, (a / c, b / c) or (b / d, -a / d): one rounding
per part and no scaling. Everything else takes the scaled path as before.

test_small_component also runs with the largest value as the large
component, and a new runtime test covers both examples with a real and an
imaginary divisor. Dependent-division kernel (2^20 threads x 64 divisions,
RTX 3070 Laptop, alternating runs, noisy): the general path changes by -11%
to +8%, divisions by a real divisor take half the time.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
EOF
git log --oneline -1
