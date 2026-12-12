# CUDA 13.5 on a GeForce RTX 3070 Laptop GPU (sm_86)

Tests of the CUDA 13.5 toolkit and of the cuBLAS that ships with CUDA 13.5.1, on one laptop GPU under WSL2.

## Highlights

| Finding | Details |
|---|---|
| `__sin2pif` (new in CUDA 13.5) keeps its max abs error at about 3.4e-7 for \|x\| up to 1e6, while `__sinf(2*pi*x)` reaches 0.38. Same speed. | [E1](#e1-__sin2pif-new-in-cuda-135) |
| CCCL 3.5 `run_to_run`: the default float `ExclusiveSum` gave a different result in 1000 of 1000 runs on the same input; `run_to_run` gave identical bits every time, with no measurable cost. | [E3](#e3-cccl-35-reproducible-float-scan) |
| cuBLAS 13.11 (CUDA 13.5.1): FP64 emulation with a fixed mantissa width turns +Inf/-Inf into NaN; cuBLAS 13.6 is correct. Reported to NVIDIA as bug 7236709. | [Part 1, finding 1](#1-fixed-mantissa-emulation-returns-nan-for-infinite-results-cublas-1311) |
| The default `PERFORMANT` strategy never selects emulation on sm_86, while `EAGER` is 5.5 to 12.4x faster at n=4096. NVIDIA replied on the forum that the cuBLAS heuristics are too conservative on sm_86; filed as bug 7237239. | [Part 1, finding 2](#2-performant-never-selects-emulation-on-sm_86), [forum thread](https://forums.developer.nvidia.com/t/cublas-fp64-emulation-performant-never-selects-emulation-on-a-geforce-rtx-3070-laptop-sm-86-intended/392028) |
| CCCL: 8 and 16-bit `cuda::std::atomic` / `cuda::atomic` hang in `compare_exchange_strong` after a wrapping `fetch_add` (`int8_t` 127 + 1), and `fetch_max` / `fetch_min` return wrong values. CUDA 13.5, `branch/3.6.x` and `main`. | issue [#13233](https://github.com/NVIDIA/cccl/issues/13233), fix PR [#13234](https://github.com/NVIDIA/cccl/pull/13234) |
| CCCL: `cuda::std::exp(complex<double>)` is off by about 1000 ulps for large real parts (wrong low part of ln 2); the fix brings it to 2 ulps. | issue [#13229](https://github.com/NVIDIA/cccl/issues/13229), fix PR [#13230](https://github.com/NVIDIA/cccl/pull/13230) |
| CCCL: `cuda::std::nextafter` and `nexttoward` for `__half` and `__nv_bfloat16` never move (`nextafter(1, 2)` returns 1). | issue [#13231](https://github.com/NVIDIA/cccl/issues/13231), fix PR [#13232](https://github.com/NVIDIA/cccl/pull/13232) |
| CCCL: `cuda::fma` on the new `cuda::fp64emu` returns 0 for `fma(a, b, -(a*b))`. | issue [#13218](https://github.com/NVIDIA/cccl/issues/13218), fix PR [#13220](https://github.com/NVIDIA/cccl/pull/13220) |
| CCCL: `cuda::fast_mod_div` returns wrong quotients for mixed 8/16-bit types. | issue [#13217](https://github.com/NVIDIA/cccl/issues/13217), **fixed** by the maintainer in [#13221](https://github.com/NVIDIA/cccl/pull/13221) (merged, marked for the 3.6 backport) |
| CCCL 3.6: the `add_overflow` / `sub_overflow` fix from `main` was missing on `branch/3.6.x`; after my note the maintainer opened a backport. | [comment](https://github.com/NVIDIA/cccl/pull/12995#issuecomment-7641171840), backport PR [#13225](https://github.com/NVIDIA/cccl/pull/13225) |

All numbers come from a single laptop GPU. See [Setup](#setup) for versions and clocks.

# Part 1: cuBLAS FP64 emulation, cuBLAS 13.6 vs 13.11 (CUDA 13.5.1)

cuBLAS can run DGEMM through fixed-point emulation (Ozaki scheme) on INT8 tensor cores.
This repo compares cuBLAS 13.6.0.2 (ships with CUDA 13.3) and cuBLAS 13.11.0.59 (ships with CUDA 13.5.1)
on the same binaries, the same GPU and the same session (runs ordered 13.6, 13.11, 13.6).

## Summary

| # | Finding | cuBLAS 13.6.0.2 | cuBLAS 13.11.0.59 |
|---|---|---|---|
| 1 | Fixed mantissa mode turns +Inf/-Inf into NaN | No: IEEE results | **Yes**, with the default special-values mask |
| 2 | Default `PERFORMANT` strategy selects emulation on sm_86 (n up to 8192) | Never | Never |
| 3 | Dynamic mode falls back to native on wide exponent ranges | Yes, from 2^±12 | No, still emulates at 2^±32 |
| 4 | EAGER dynamic emulation, n=2048 to 4096 | Ozaki-I kernel | Ozaki-II + binned kernels: 1.15 to 1.86x slower, smaller error |

## Setup

| Item | Value |
|---|---|
| GPU | GeForce RTX 3070 Laptop GPU, compute capability 8.6, 8 GB |
| Driver | 621.47 (R620), Windows 11 + WSL2 Ubuntu 26.04.1 |
| Build | CUDA 13.3.1, nvcc 13.3.73; the 13.11 library is loaded through `LD_LIBRARY_PATH` without rebuilding |
| cuBLAS 13.11.0.59 | `libcublas-linux-x86_64-13.11.0.59-archive.tar.xz` from the CUDA 13.5.1 redistributables, sha256 verified |
| Power | AC; SM clock varied between about 900 and 2000 MHz across runs |

Laptop clocks move, so compare ratios from interleaved or alternating runs, not absolute times across tables.

## 1. Fixed mantissa emulation returns NaN for infinite results (cuBLAS 13.11)

`src/special_min.cu`: A(0,0)=+Inf, A(1,0)=-Inf, A(2,0)=NaN, every other entry of A and B in [0.5, 1).
IEEE result: row 0 is +Inf, row 1 is -Inf, row 2 is NaN.

| Configuration (EAGER) | cuBLAS 13.6.0.2 | cuBLAS 13.11.0.59 |
|---|---|---|
| native | +Inf / -Inf / NaN | +Inf / -Inf / NaN |
| dynamic mantissa | +Inf / -Inf / NaN | +Inf / -Inf / NaN |
| fixed 55 bits, default special-values mask | +Inf / -Inf / NaN | **NaN / NaN / NaN** |
| fixed 55 bits, `CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE` | +Inf / -Inf / NaN | NaN / NaN / NaN |
| fixed 31 bits, default mask | +Inf / -Inf / NaN | **NaN / NaN / NaN** |

Same at n=256, 1024 and 4096. Finite rows are identical between the two versions.
The documented default mask includes signed infinities.

Reported to NVIDIA as bug 7236709 (the bug page is visible only to the reporter and NVIDIA).

## 2. PERFORMANT never selects emulation on sm_86

Plain `cublasDgemm`, emulation enabled only through environment variables (`src/dgemm_plain.cu`):

| Setting | cuBLAS 13.6, n=4096 | cuBLAS 13.11, n=4096 | cuBLAS 13.11, n=8192 |
|---|---|---|---|
| none | 505 to 799 ms | 885 to 979 ms | 4.75 s |
| `CUBLAS_EMULATE_DOUBLE_PRECISION=1` | 505 to 827 ms | 604 to 823 ms | 5.08 s |
| `...=1` + `CUBLAS_EMULATION_STRATEGY=eager` | 70 to 94 ms | 114 to 132 ms | 0.78 s |

`cublasGemmEx` with `CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` and the default strategy also stays native
(13.6: 594 to 636 ms, 13.11: 536 ms, n=4096). With cuBLAS 13.6, Nsight Systems shows only
`cutlass_80_tensorop_d884gemm` for the default run and `cublasLt_fused_imma_dgemm_kernel_sm80` for EAGER.

With a 1 GiB user workspace and 10 interleaved rounds at n=4096 (`src/emu_check2.cu`), EAGER dynamic was
12.2x and 12.4x faster than native with cuBLAS 13.6 (two runs) and 5.5x faster with cuBLAS 13.11.

Asked on the NVIDIA Developer Forums whether this is intended:
[cuBLAS FP64 emulation: PERFORMANT never selects emulation on a GeForce RTX 3070 Laptop (sm_86). Intended?](https://forums.developer.nvidia.com/t/cublas-fp64-emulation-performant-never-selects-emulation-on-a-geforce-rtx-3070-laptop-sm-86-intended/392028)

## 3. Wider exponent coverage in cuBLAS 13.11

Entries U(-1,1) scaled by 2^k, k uniform in [-e, e], n=1024, EAGER dynamic vs native (`src/emu_bench.cu`):

| e | cuBLAS 13.6 | cuBLAS 13.11 |
|---|---|---|
| 8, 10 | emulates, 3.9 to 4.9x faster | emulates, 3.2 to 5.3x faster |
| 12 to 32 | falls back to native (same time, same error) | emulates, 3.6 to 4.0x faster |
| max error, e=12 to 32 (units of 2^-53) | 18 to 29 (native) | 0.97 to 1.57 |

## 4. EAGER dynamic emulation is slower but more accurate in cuBLAS 13.11

Alternating processes, 6 rounds, `CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager`:
cuBLAS 13.11 was slower in 12 of 12 pairs, by 1.15 to 1.86x at n=2048 and 1.26 to 1.73x at n=4096.
At n=4096 on uniform data the max error dropped from 0.104 to 0.061 (units of 2^-53).

| cuBLAS | Main kernels, EAGER, n=4096 |
|---|---|
| 13.6.0.2 | `cublasLt_fused_imma_dgemm_kernel_sm80` (90% of GPU time) |
| 13.11.0.59 | `nvjet_sm86_biu_mma_*`, `prolog_mod_dfma<oz2_int8_dgemm>`, `nvjet_sm86_tst_mma_*_binnedesc`, `binned_quantizer` |

## Earlier single-version results (cuBLAS 13.6.0.2)

- Accuracy, uniform data, 2000 sampled entries vs an 80-bit `long double` reference, normalized by sum |a_ik b_kj|:
  emulated max 0.10 to 0.16 vs native max 2.6 to 2.8 (units of 2^-53), n=1024 to 4096.
- Fixed mantissa sweep, n=4096: 23 bits is 41x faster than native with FP32-level error; 55 bits is 10.7x faster with FP64-level error.
- A max mantissa bit count set on a handle stays in effect after switching back to dynamic mode and can force a silent fallback.
- Results were bitwise identical over 20 runs, with and without a user workspace.

## Reproduce

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -o special_min src/special_min.cu -lcublas
nvcc -O3 -std=c++17 -arch=sm_86 -o dgemm_plain src/dgemm_plain.cu -lcublas
nvcc -O3 -std=c++17 -arch=sm_86 -o emu_bench   src/emu_bench.cu   -lcublas
nvcc -O3 -std=c++17 -arch=sm_86 -o emu_check2  src/emu_check2.cu  -lcublas
./special_min 1024
CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager ./dgemm_plain 4096 5
```

`scripts/fetch_cublas_13.5.1.sh` downloads only libcublas 13.11.0.59 (803 MB). `scripts/run_ab_all.sh` and
`scripts/run_followup.sh` produce every file in `results/`.

# Part 2: CUDA 13.5 toolkit features on the same GPU

Installed next to CUDA 13.3 (minimal set: nvcc 13.5.79, CCCL 3.5.0, tileiras 13.5, compute-sanitizer; 245 MiB).
Same laptop, same driver 621.47. Scripts: `scripts/run_e1_e3_e4.sh`, `scripts/run_e3_e4_rerun.sh`, `scripts/run_e2.sh`.

## Summary

| Area | Result |
|---|---|
| `__sin2pif` (new) | Max abs error stays at about 3.4e-7 for \|x\| up to 1e6; `__sinf(2*pi*x)` reaches 0.38. Same speed. Compiles to a single `MUFU.SIN`. |
| CCCL 3.5 float scan | Default float `ExclusiveSum` changed in every run (CCCL 3.3 and 3.5). `run_to_run` gave identical bits in every run and across processes, with no measurable cost. |
| Batched copies in graphs | Capture works even for a CUDA 13.3 binary on the 13.5 driver, but the 13.3 runtime returns `cudaErrorUnknown` for the node type. On WSL, a captured batch of 4096 small H2D copies runs 16 to 52x faster than 4096 `cudaMemcpyAsync` calls. |
| cuTile Python on sm_86 | Runs and is correct with tileiras 13.3 and 13.5. Best FP16 GEMM tile reaches 0.83 to 0.85 of cuBLAS; the 128x256x64 tile is 2.2x slower than 128x128x32. No difference between tileiras 13.3 and 13.5. |

## E1: `__sin2pif` (new in CUDA 13.5)

`src/e1/trig2pi.cu`. Reference: `sinpi(2.0 * (double)x)`. 2^24 inputs per range. With CUDA 13.3 the intrinsic does not exist
(`identifier "__sin2pif" is undefined`).

| Max abs error | \|x\| <= 1 | \|x\| <= 100 | \|x\| <= 1e4 | \|x\| <= 1e6 |
|---|---|---|---|---|
| `__sin2pif(x)` | 3.40e-7 | 3.39e-7 | 3.37e-7 | 3.27e-7 |
| `__sinf(2*pi*x)` | 5.25e-7 | 4.80e-5 | 6.14e-3 | 3.83e-1 |
| `sinf(2*pi*x)` | 4.16e-7 | 4.79e-5 | 3.69e-3 | 4.14e-1 |
| `sinpif(2*x)` | 5.08e-8 | 5.25e-8 | 4.92e-8 | 4.37e-8 |

Throughput (2^24 threads x 512 evaluations): `__sin2pif` 14.42 ms, `__sinf(2*pi*x)` 14.20 ms, `sinpif(2x)` 44.64 ms,
`sinf(2*pi*x)` 232.95 ms. SASS: `__sin2pif` is one `MUFU.SIN`; `__sinf(2*pi*x)` is `FMUL`, `FMUL.RZ`, `MUFU.SIN`.

## E3: CCCL 3.5 reproducible float scan

`src/e3/scan_det.cu`: `cub::DeviceScan::ExclusiveSum` on float32, values U(-1,1) * 2^k, k in [-20, 20], env API.
Each run is compared bit by bit with the first run.

| n | CCCL 3.3.4 default: runs differing, elements differing | CCCL 3.5.0 default | CCCL 3.5.0 `run_to_run` |
|---|---|---|---|
| 1e6 | 1000/1000, 84.8% | all runs, 73 to 85% | 0 runs |
| 1e7 | 1000/1000, 97.2% | all runs, 96.5 to 98.2% | 0 runs |
| 1e8 | 200/200, 99.6% | all runs, 99.5% | 0 runs |

The `run_to_run` final value was identical across separate processes (`results/e3_scan.txt`, `results/e3_scan_interleaved.txt`). Interleaved timing (100 rounds),
`run_to_run` / default median: 1.005 (1e6), 1.013 (1e7), 0.988 (1e8); quartiles within 0.92 to 1.14.
CCCL 3.3 has no env overload of `InclusiveSum` and rejects `run_to_run` for float scans at compile time.

## E4: `cudaMemcpyBatchAsync` and graphs

`src/e4/batch_capture.cu`, built with CUDA 13.3 (runtime 13030) and 13.5 (runtime 13050), both on the 13.5 driver.

- Capture of `cudaMemcpyBatchAsync`: succeeds with both runtimes (one node, data correct after launch).
  `cudaGraphNodeGetType` returns node type 14 with the 13.5 runtime and `cudaErrorUnknown` with the 13.3 runtime.
- WSL2, 4096 copies of 256 B, H2D (13.3 build / 13.5 build): loop of `cudaMemcpyAsync` 294.1 / 165.7 ms,
  `cudaMemcpyBatchAsync` 26.8 / 20.8 ms, graph of the loop 111.2 / 171.3 ms, graph of the batch 5.6 / 10.6 ms.
- Same for D2D: loop 131.0 / 101.2 ms, batch 85.4 / 143.0 ms, graph of the loop 10.2 / 10.1 ms, graph of the batch 10.1 / 9.9 ms.
  For D2D the batch call alone does not help; graphs help either way.

## E2: cuTile Python 1.8.1 on sm_86

`src/e2/cutile_bench.py`, run with tileiras 13.3, 13.5, 13.3 (separate caches). GPU time per call from 20 back-to-back launches,
median of 7 rounds. Baseline: `cupy.matmul` (cuBLAS) in the same run; a C++ `cublasGemmEx` FP16 run gave 31.2 TFLOPS cold and
18.9 TFLOPS warm at n=4096, matching `cupy.matmul` when warm.

| FP16 GEMM n=4096 | tileiras 13.3 (run 1) | tileiras 13.5 | tileiras 13.3 (run 2) |
|---|---|---|---|
| cuBLAS (`cupy.matmul`) | 6.92 ms | 7.24 ms | 7.08 ms |
| cuTile 128x128x32 | 8.15 ms (0.85x) | 8.51 ms (0.85x) | 8.50 ms (0.83x) |
| cuTile 128x256x64 | 18.36 ms | 18.38 ms | 18.29 ms |

Row softmax (FP16, one row per block): 327 to 346 GB/s, about 73 to 77% of the 448 GB/s theoretical bandwidth.
Max relative error vs an FP32 reference: 2.7e-4 (n=2048) and 3.8e-4 (n=4096).
`results/e2_cutile_v1_flawed_timing.txt` is an earlier run that timed single launches; host launch time leaked into it, do not use it.

## Not done

cuSPARSE 13.5 and Nsight Compute 2026.4 were not tested. Compute Sanitizer needs `EnableDebuggerInterface.bat` run as administrator on the Windows host before it works under WSL2, so it was not used.

# Part 3: issues found in a second pass (CUDA 13.5, CCCL 3.5)

## Reported

| Issue | Where | Minimal reproducer |
|---|---|---|
| `cub::DeviceReduce::Sum` with `determinism::gpu_to_gpu` returns NaN when the input contains ±inf, and a small negative nonzero value for an all-zero input (float and double). Same in CCCL 3.3.4, 3.5.0 and `main`, also with the open fix for #12993 applied. | [NVIDIA/cccl#13214](https://github.com/NVIDIA/cccl/issues/13214) | `src/e10/g2g_min.cu` |
| `cuStreamBeginRecaptureToGraph` (new in 13.5): an extra trailing node fails with `cudaErrorGraphRecaptureFailure`, but the capture stays active and `cudaStreamEndCapture` returns `cudaSuccess` with the old graph, so the extra work is silently dropped. Plain capture invalidates in the same situation. | NVIDIA bug 7236999 | `src/e4/recapture_min.cu` |
| WSL2: a `cudaMallocAsync` from the default pool costs about 2.5 to 3 ms after each synchronize (release threshold 0). The CUB single-call API allocates temp storage this way on every call: `DeviceReduce::Sum` on 2^20 ints takes 2.65 ms instead of 0.039 ms with preallocated temp storage (67x). Setting the pool release threshold to `UINT64_MAX` removes the difference. Native Linux not tested. | NVIDIA bug 7237002 | `src/e6/mallocasync_cost.cu`, `src/e6/single_call_overhead.cu` |
| Addendum to bug 7236709: fixed-mantissa emulation in cuBLAS 13.11 also turns ±inf in **B** into NaN. | NVIDIA bug 7236709 (comment) | `src/special_min_b.cu` |

## Checked, no problem found

| Area | What was checked | Result |
|---|---|---|
| `cub::DeviceBatchedTopK` (new in 3.5) | ~4.2M segments: k = 0, k > size, empty segments, negative k, ties, ±0, INT_MIN/INT_MAX, f64, pairs up to 8192 per segment, guard slots after each output segment | All correct, no out-of-bounds writes. 6 to 42x faster than segmented sort. A loose compile-time bound on the segment size costs up to 13.8x (`results/e5_*`) |
| CUB public tuning API | Custom policy selectors, a selector that only changes the sm_86 policy, out-of-range policies | Takes effect; bad policies are rejected at compile time or return `cudaErrorInvalidValue` (`results/e6_tune_reduce.txt`) |
| `gpu_to_gpu` across architectures | Policies of sm_60, sm_86, sm_90+ and others forced through `cuda::execution::tune` | Bit-identical results on finite data (`results/e10_reduce_determinism.txt`) |
| Device-resident `num_items` (`cuda::args::deferred`) | 18 sizes, same bits as host-side sizes, one CUDA graph replayed with different sizes | All correct (`results/e9_deferred_num_items.txt`) |
| `__sin2pif`, `__cos2pif`, `__sincos2pif` | All 2^32 float inputs against the documented special cases and a double reference | Every special case holds; max abs error 3.40e-7 (2^-21.49) everywhere (`results/e8_trig2pi_exhaustive.txt`) |
| BLAS semantics under FP64 emulation, cuBLAS 13.6 vs 13.11 | beta = 0 with NaN C, alpha = 0, k = 0, NaN in lda padding, overflow, batched, transposes, DSYRK/DSYR2K/DSYMM/DTRMM/DTRSM with NaN in the unreferenced triangle | All correct except the ±inf issue above. cuBLAS 13.11 now also emulates DSYRK/DSYR2K (`results/e7_*`, `results/e12_*`) |
| Scans and Min/Max with special values | run_to_run scans with zeros, -0, ±inf, NaN, overflow; Min/Max with NaN under every determinism level | Correct (`results/e11_scan_special.txt`, `results/e14_minmax_nan.txt`) |

# Part 4: third pass (CUDA 13.5, CCCL 3.5.0 and CCCL main)

libcu++ functions were tested against the CCCL 3.5.0 headers that ship with CUDA 13.5, CCCL `main`
at 4733e10 (3.7.0), and `branch/3.6.x` at 3192556d31 (the upcoming 3.6.0), so that only problems still present
in `main` are reported as new bugs.

## Reported

| Issue | Where | Minimal reproducer |
|---|---|---|
| `cuda::fast_mod_div<T>` returns a wrong quotient and remainder when the divisor type and the dividend type are different 8-bit or 16-bit types, e.g. `uint8_t{200} / fast_mod_div<uint16_t>(3)` is 0. The documented constraint allows these types. Same in CCCL 3.3.4, 3.5.0, `branch/3.6.x` and `main`, host and device. Cause: the multiply-high runs in the promoted common type (`int`). A one-line fix passes the exhaustive test (`results/e16_fmd_fix.txt`). | issue [NVIDIA/cccl#13217](https://github.com/NVIDIA/cccl/issues/13217); the maintainer of `fast_mod_div` fixed it in [#13221](https://github.com/NVIDIA/cccl/pull/13221), so my PR [#13219](https://github.com/NVIDIA/cccl/pull/13219) was closed in its favor | `src/e16/fmd_min.cu` |
| `cuda::fma` on `cuda::fp64emu` (software FP64 emulation, new in CCCL 3.6, documented as correctly rounded) returns 0 whenever the exact result is 62 or more binades below the product, e.g. `fma(a, b, -(a*b))`, the error-free product used by double-double arithmetic. `__fma_rn/rz/ru/rd` too. Same on `branch/3.6.x`. Cause: `countl_zero(m[0] + 64)` instead of `countl_zero(m[0]) + 63` in the normalization; with that change every test passes, including all 26 fpemu unit tests and exact cancellations. | issue [NVIDIA/cccl#13218](https://github.com/NVIDIA/cccl/issues/13218), fix with a new unit test in PR [#13220](https://github.com/NVIDIA/cccl/pull/13220) | `src/e23/fma_min.cu` |
| `cuda::std::exp(complex<double>)` is off by about `\|re\| / ln(2)` ulps (about 1000 ulps near `\|re\|` = 700); `pow` too. `complex<float>` is fine. Same in 3.5.0, `branch/3.6.x` and `main`. Cause: the range reduction subtracts `j * __ln2()` (ln 2 rounded to nearest) and then corrects with the low part that belongs to ln 2 rounded up (`-8.78e-17` instead of `+2.32e-17`). With the right constant the worst case over 262144 inputs drops from about 1000 to 2 ulps. | issue [NVIDIA/cccl#13229](https://github.com/NVIDIA/cccl/issues/13229), fix with a new test in PR [#13230](https://github.com/NVIDIA/cccl/pull/13230) | `src/e26/complex.cu`, `src/e26/cexp_ref.cpp` |
| `cuda::std::nextafter` and `nexttoward` for `__half` and `__nv_bfloat16` never move: they step in `float` and round back, so they return `x` for every non-NaN `x` and `y != x` (380920 of 380924 cases for `__half`, the rest are zeros changing sign). `nextafter(__half(1), __half(2))` is 1. Same in 3.5.0, `branch/3.6.x` and `main`, host and device; `cuda::std::simd::nextafter` inherits it. | issue [NVIDIA/cccl#13231](https://github.com/NVIDIA/cccl/issues/13231), fix in PR [#13232](https://github.com/NVIDIA/cccl/pull/13232) (steps on the 16-bit encoding; all 65536 encodings match a bit-level reference) | `src/e26/nvfp16_exact.cu`, `src/e26/nvfp16_host.cpp` |
| 8 and 16-bit `cuda::std::atomic` / `cuda::atomic` keep the value in a 32-bit word and `fetch_add` adds on the whole word, so a wrap (`int8_t` 127 + 1) leaves the word `0x00000080` instead of `0xFFFFFF80`. After that, `compare_exchange_strong` with the current value **never returns** (signed types: `int8_t`, `int16_t`, `char`) and a `compare_exchange_weak` loop never succeeds; `fetch_max` / `fetch_min` return wrong values for all 8 and 16-bit types (`uint8_t` 255 + 1, `fetch_max(5)` leaves 0). Same in CUDA 13.5, `branch/3.6.x` and `main`, host and device. `atomic_ref` is fine. | issue [NVIDIA/cccl#13233](https://github.com/NVIDIA/cccl/issues/13233), fix with a new test in PR [#13234](https://github.com/NVIDIA/cccl/pull/13234) (10 hangs and 24 wrong results in the matrix go to none) | `src/e27/atomic_repro.cu`, `src/e27/atomic_small2.cu` |
| `PERFORMANT` never selects FP64 emulation on sm_86 (Part 1, finding 2). NVIDIA answered on the forum that the cuBLAS heuristics are too conservative on sm_86 and asked for a bug. | NVIDIA bug 7237239 | `src/dgemm_plain.cu`, `src/emu_check2.cu` |

## Bugs in CCCL 3.5.0 (CUDA 13.5) that are already fixed in CCCL `main`

These were not filed as new issues. One of them is still on `branch/3.6.x`, so I asked for a backport
[on the PR that fixed it](https://github.com/NVIDIA/cccl/pull/12995#issuecomment-7641171840); the maintainer
opened backport PR [#13225](https://github.com/NVIDIA/cccl/pull/13225).

| Function | Wrong result in 3.5.0 | `branch/3.6.x` (3.6.0) | `main` |
|---|---|---|---|
| `cuda::ipow` | `ipow(2u, 31u) == 0`, `ipow(-2, 31) == 0`, `ipow(0x80000000u, 1u) == 0` | fixed (backport #12354) | fixed (#12324) |
| `cuda::add_overflow` (device code only) | misses the overflow with mixed signedness, e.g. `add_overflow<int8_t>(int8_t{-120}, uint8_t{248})` or `add_overflow<int64_t>(int64_t{-2}, UINT64_MAX)` | **still wrong**: 21 failing type combinations (backport PR #13225 open) | fixed (#12995) |
| `cuda::sub_overflow` (device code only) | misses a few overflows with mixed 32/64-bit types | **still wrong**: 4 failing type combinations (backport PR #13225 open) | fixed (#12995) |
| `cuda::div_overflow` | reports an overflow when the quotient is 0 and the result type is unsigned, e.g. `div_overflow<unsigned>(-1, 2u)` | fixed | fixed (#11658) |
| `cuda::std::from_chars` | accepts some out-of-range input with success, e.g. `"2559"` parses to `uint8_t` 255 | fixed | fixed (#10854) |

Output for 3.5.0: `results/e16_intmath_rest.txt`, `results/e16_ipow_min.txt`, `results/e21_overflow.txt`, `results/e22_charconv.txt`.
Output for `branch/3.6.x`: `results/*_cccl_3.6.x.txt`. Output for `main`: `results/*_cccl_main.txt`.

## Checked, no problem found

| Area | What was checked | Result |
|---|---|---|
| `cuda::ilog2`, `ceil_ilog2`, `ilog10`, `ceil_ilog10` | all 2^32 `uint32` and `int32` values on the device, powers of 2 and 10 with neighbours for 8 to 128-bit types | correct (`results/e16_*`) |
| `bit_compress`, `bit_expand`, `bit_repeat`, `bit_reverse`, `shl`, `shr` (new in 3.5) | all 2^32 `uint16` (value, mask) pairs, random 32 to 128-bit, every shift from -140 to 140 and the extremes for 10 value types x 6 shift types, host and device | correct |
| `cuda::isclose` (integers), `isqrt`, `mul_hi` | random and edge values, all 2^32 `uint32` for `isqrt` | correct |
| `cub::DeviceFind::LowerBoundSortedValues` / `UpperBoundSortedValues` (new in 3.5) | 6555 cases: duplicates, constant ranges, values outside the range, 7 key types, `greater`, mixed offset types, 40M x 40M | correct (`results/e17_find_sorted.txt`) |
| cuSPARSE 12.9.8 (CUDA 13.5) and 12.8.2 (CUDA 13.3) | `SpGEAM` against a host reference (1074+ cases), the documented bit-wise determinism of SpMV `CSR_ALG2`/`COO_ALG2` and SpMM `CSR_ALG3`/`COO_ALG2`, `beta = 0` with NaN in y, `alpha = 0` with Inf in A, `nnz = 0` | correct in both; the documented non-deterministic algorithms do vary (`results/e18_cusparse_13.5_all.txt`, `results/e18_cusparse_13.3_all.txt`) |
| fp8 `ue5m3` (new in CUDA 13.5) and the new fp8/fp6/fp4 to `bf16` conversions | all 2^32 floats, all half and bf16 values, double midpoints, 4 rounding modes x 2 saturation modes, host and device | correct (`results/e19_ue5m3.txt`) |
| `__funnelshift_*`, `__dp4a`, `__dp2a_*`, `__ldg`, `__activemask` (reimplemented in CUDA 13.5) | 754M random argument sets, constant arguments, nvcc 13.3 and 13.5, -O0 and -O3 | correct (`results/e20_intrinsics.txt`) |
| `cuda::{add,sub,mul,div}_overflow`, `overflow_cast`, saturating variants (CCCL `main`) | 568 type combinations, all 8-bit pairs, edge and random wider values, host and device | correct in `main` |
| `cuda::std::to_chars` / `from_chars` (integers) | every base, every too-short buffer, invalid and out-of-range input; 8 to 64-bit types against libstdc++, 128-bit against a reference that agrees with libstdc++ on all other types | correct in `main` (`to_chars` also in 3.5.0) |
| `cuda::fp64emu` `+ - * / sqrt`, conversions, `__dadd/__dsub/__dmul/__ddiv/__dsqrt` with all 4 rounding modes | 4M to 6M cases each including subnormals, infinities, NaN, ties, near overflow, host and device, against native `double` and the native intrinsics | bit-exact (`results/e23_*`) |
| `cuda::std` classification (`fpclassify`, `isnan`, `isinf`, `isfinite`, `isnormal`, `signbit`) for `__half`, `__nv_bfloat16` and the fp8/fp6/fp4 types | every encoding of all 9 types, host and device | correct in `main` (`results/e26_narrow_class_main.txt`); 3.5.0 has no overloads for `ue5m3` |
| `cuda::fp64emu` and `cuda::fpmp` conversions and basic operations, `fp64_custom` in 10 formats, `cuda::simd` extensions, `clmul`, MWC engines, `lerp`, `sincos`, `__float128` `remainder`/`remquo`/`nextafter`/`frexp`/`fdim` (host) | edge and random values, host and device | correct or within the documented bounds (`results/e24_*`, `e25_*`, `e26_*`) |
| `cuda::std::complex<double>` and `<float>`: 19 functions (`exp` to `atanh`, `pow`, `abs`, `arg`) | 65k inputs per function and type plus a 15 x 15 grid of special values, host and device, against binary128 (libquadmath) | within 5 ulps except `exp<double>` (#13229) and `pow`, which inherits it; special-value differences are signs Annex G leaves unspecified (`results/e27_cx_main.txt`) |
| `cub::DeviceTransform` (1 and 2 inputs, 2 outputs, `TransformIf`, `Fill`, `Generate`), `thrust::copy`, `thrust::transform` | 8 element types of 1 to 16 bytes, input and output offsets 0 to 15 elements, 39 sizes up to 65537 plus 16.7M, guard bytes around the output | correct, no out-of-bounds writes (about 640k runs, `results/e27_xform_sweep_main.txt`) |
| CUB / Thrust with 2,148,532,301 real `uint8` items (more than `INT_MAX`) | `ArgMax`/`ArgMin` indices and ties beyond 2^31, `Reduce`, `InclusiveSum`, `ExclusiveScan`, `AdjacentDifference`, `Transform`, `HistogramEven`, `RadixSort`, `Partition`, `Select::If`, `RunLengthEncode`, `Unique`, `thrust::find`/`count` | correct (`results/e27_largen_main.txt`) |
| `thrust::set_union/intersection/difference/symmetric_difference` (keys and `_by_key`), new CUB implementation in `main` | 5 key types, `less` and `greater`, 20 size and duplicate patterns up to 3.5M items, which duplicates are emitted checked through unique values, against `std::set_*` | correct (1600 runs, `results/e27_setops_main.txt`) |
| `cub::DeviceTopK` `Max`/`Min` `Keys`/`Pairs` | 5 key types, 15 sizes up to 3M, k from 1 to n + 5, 5 key patterns with heavy ties | correct (10000 runs, `results/e27_topk_main.txt`) |
| `cuda::atomic_ref<float/double>` `fetch_max` / `fetch_min` | 10 x 10 pairs of negative values, signed zeros, infinities and NaN, host vs device global vs device shared, against the rule `less(old, v) ? v : old` | consistent and correct (`results/e27_atomic_fminmax_main.txt`) |
