## Description

closes #13251

`cuda::std::numeric_limits` for six of the narrow floating-point types reported `min_exponent`, `max_exponent` and `min_exponent10` one below what [numeric.limits.members] defines. The specializations used the unbiased exponent of `min()` and `max()` and `floor` for `min_exponent10`, while `__half`, `__nv_bfloat16`, `float` and `__nv_fp8_ue5m3` use the definition (`radix` raised to one less than the value is a normal number or the largest finite value). The frexp test in `exponential_functions.pass.cpp` relies on that definition too: it expects `frexp(max())` to return `max_exponent` and `frexp(min())` to return `min_exponent`.

| Type | `min()` | `max()` | `min_exponent` | `max_exponent` | `min_exponent10` |
|---|---|---|---|---|---|
| `__nv_fp8_e4m3` | 2^-6 | 448 | -6 → -5 | 8 → 9 | -2 → -1 |
| `__nv_fp8_e5m2` | 2^-14 | 57344 | -15 → -13 | 15 → 16 | -5 → -4 |
| `__nv_fp8_e8m0` | 2^-127 | 2^127 | -127 → -126 | 127 → 128 | -39 → -38 |
| `__nv_fp6_e2m3` | 1 | 7.5 | 0 → 1 | 2 → 3 | 0 |
| `__nv_fp6_e3m2` | 0.25 | 28 | -2 → -1 | 4 → 5 | -1 → 0 |
| `__nv_fp4_e2m1` | 1 | 6 | 0 → 1 | 2 → 3 | 0 |

`max_exponent10`, `__nv_fp8_ue5m3` and all other members are unchanged. The three tests that asserted the old values are updated.

Inside libcu++, `hypot`, `complex` and `fptool_stat` read these constants for `float`, `double` and `long double` only. The one generic user that sees the narrow types is the constant-wrapper value-preserving check in `__simd/concepts.h` (`__width <= numeric_limits<_To>::max_exponent && __mantissa_bits <= numeric_limits<_To>::digits`). With the old values it rejected integer constants that are exactly representable, such as 256 and 448 for `__nv_fp8_e4m3` or 2^127 for `__nv_fp8_e8m0`; with the new values they are accepted. For `__nv_fp8_e4m3` the exponent and digit test cannot see that the top encoding of the last binade (480) is NaN, so 480 now passes it too. I can add a `max()` bound to that check in this PR if you prefer.

Tests: `min_exponent`, `max_exponent`, `min_exponent10`, `max_exponent10` and `const_data_members` pass in C++17 and C++20 on host and device, and `numeric.limits/default` in C++20 (nvcc 13.5, GCC host, sm_86).

## Checklist
- [x] New or existing tests cover these changes.
- [x] The documentation is up to date with these changes.
