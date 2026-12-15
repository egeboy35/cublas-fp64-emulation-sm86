#!/bin/bash
TR="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka"
cd /root/lab/wt-cdiv
git add --sparse libcudacxx/include/cuda/std/__complex/complex.h libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops/complex_divide_range.pass.cpp
git commit -q -m "Scale the dividend in complex division only where it is needed

Scaling the dividend down by its own exponent lost a much smaller
component: (0x1p1000, 0x1p-1000) / (1, 0) had an imaginary part of 0.
Scale a tiny dividend up, which is exact, and scale a large one down
by 2^-3 only if the partial products overflow. Add the review case,
components at the ends of the exponent range, and two divisions that
the logb fix in #13265 changes, to the test.

$TR"
git log --oneline -1
cd /root/lab/wt-conj
git add --sparse libcudacxx/include/cuda/std/__linalg/conj_if_needed.h libcudacxx/include/cuda/std/__linalg/conjugated.h
git commit -q -m "Apply the review suggestions to conj-if-needed

Use the non-deleted declaration on GCC < 12 and MSVC, as for begin and
end in __ranges/access, rename the concept to _HasADLConj, and call conj
with cuda::std::conj in scope. The non-deleted declaration returns void,
so the concept also requires a non-void result; otherwise every type
would count as having an ADL conj on those compilers.

$TR"
git log --oneline -1
cd /root/lab/wt-ilogb
git add --sparse libcudacxx/include/cuda/std/__cmath/logarithms.h
git commit -q -m "Keep ilogb of zero, infinity and NaN constexpr without a constexpr bit_cast

The integer field classification reads the storage first, which is not
a constant expression without a constexpr bit_cast. Use it only when
bit_cast is constexpr, as logb already does.

$TR"
git log --oneline -1
