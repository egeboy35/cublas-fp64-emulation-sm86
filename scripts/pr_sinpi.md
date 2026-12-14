## Description

`fp64mp2` `sinpi`, `cospi` and `sincospi` were a double-precision fallback: the two limbs were added into one `double` and passed to `::sinpi` / `::cospi` on the device and to `std::sin(x * pi)` / `std::cos(x * pi)` on the host. On `main` (a79a155) that gives three problems:

1. **Host results are wrong, not just imprecise, once `pi * x` is large.** `sinpi(2^53)` returns -0.89, `cospi(1e17)` returns -0.53, `sinpi(1e300)` returns -0.90 (all should be 0 or 1). Integers and half-integers are not exact either (`sinpi(1) = 1.2e-16`, `cospi(0.5) = 6.1e-17`, already listed in #12550).
2. **On host and device, the low limb is dropped before the reduction, so its parity and fraction are lost.** `cospi(fp64mp2(0x1p53, 1.0))`, i.e. x = 2^53 + 1, returns +1 on the device instead of -1. `sinpi(fp64mp2(1.0, 0x1p-60))` returns 0 on the device and +1.2e-16 on the host; the correct value is -pi * 2^-60.
3. **Accuracy is that of a double**, about 2^-34 relative next to integers, while `fp64mp2` `sin` and `cos` are double-double since #12910.

## Fix

A `fp64mp2` overload of `__internal_fpmp2_sincospi_core`, following the `fp32mp2` one:

- each limb is split into its nearest integer and its fraction (`v - rint(v)` is exact), and the parity comes from both, so the low limb counts at every magnitude;
- the fraction is folded into [-1/4, 1/4] exactly as for `fp32mp2`, multiplied by a pi pair and handed to `__internal_fpmp2_sin_or_cos_kernel`, the kernel `fp64mp2` `sin` and `cos` already use;
- below 2^-500, `sinpi(f) = pi * f` on an argument scaled by 2^500, so the low limb stays normal;
- the signed-zero rules of IEEE 754-2019 9.2 are the ones the `fp32mp2` core applies.

`sinpi` and `cospi` evaluate one kernel, `sincospi` both. Host and device now return the same bits. The comment in `fpmp_math.h` that said `fp64mp2` stays on the double fallback is updated.

## Results

RTX 3070 Laptop (sm_86), CUDA 13.5. Largest relative error against a binary128 reference (each limb reduced mod 2 exactly), over 2^18 random arguments, in u^2 = 2^-106. The `main` columns take the worse of sinpi and cospi.

| Arguments | `main` host | `main` device | this PR (host = device) |
|---|---|---|---|
| 2^-40 to 2^20 | 7e25 | 3e25 | 3.1 |
| next to an integer | 1.6e34, nonzero where the result is 0 | 8e31 | 2.8 |
| next to a half-integer | 4.9e32, nonzero where the result is 0 | 8e31 | 3.6 |
| 2^52 to 2^60, fraction or parity in the low limb | 3.4e37 | 2.1e37 | 2.5 |

A second run from 2^-1070 to 2^20 and up to 2^1022 with arbitrary low limbs stays at or below 3.1u^2.

**Cost.** On the device, `sinpi` of 2^22 arguments goes from 0.64 ms to 4.6 ms and `sincospi` from 1.2 ms to 7.9 ms; `fp64mp2` `sin` takes 4.35 ms on the same data. If the old speed matters, I can keep `::sinpi` for `fp64mp2_low` behind the exact limb split, which still fixes 1 and 2.

## Tests

New `cuda/fp/units/fpmp/math_trigpi_fp64mp2.pass.cpp`, for `fp64mp2`, `fp64mp2_low` and `fp64mp2_high`:

- 14 arguments against binary128 references within 4u^2 (the reference agrees with two MPFR rows of `math_trig.pass.cpp` to about 2^-108);
- exact integers and half-integers up to `DBL_MAX` with the signed-zero rules;
- parity and fraction held by the low limb, e.g. (2^53, 1), (2^60, 3), (2^52, 0.5), (2^60, -0.5);
- NaN and infinities, and `sincospi` equal to `sinpi` and `cospi`.

It fails on `main` and passes here in C++17 and C++20, on host and device. `math_trig`, `math`, `math_special_values` and `math_reduction` still pass.

Fixes #13289. Related: #12550 (its `fp64mp2` `sinpi` / `cospi` host items).

Written with Claude (Opus 5.5); I ran every number above on the hardware listed.

## Checklist
- [x] I am familiar with the [Contributing Guidelines](https://github.com/NVIDIA/cccl/blob/main/CONTRIBUTING.md).
- [x] New or existing tests cover these changes.
- [x] The documentation is up to date with these changes.
