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
| CCCL: `linear_congruential_engine` with `m == 0` (modulus 2^w) divides by zero in `discard()` and `seed(seed_seq&)`: SIGFPE on the host, a silently wrong stream on the GPU. Two more overflows give wrong values for valid parameters. | issue [#13249](https://github.com/NVIDIA/cccl/issues/13249), fix PR [#13250](https://github.com/NVIDIA/cccl/pull/13250), [Part 5](#part-5-fourth-pass-random-linalg-numeric_limits) |
| CCCL: `generate_canonical` can return exactly 1.0, so `exponential_distribution<float>` returns `inf` about once in 22 million draws with `philox4x32`. | issue [#13252](https://github.com/NVIDIA/cccl/issues/13252), fix PR [#13253](https://github.com/NVIDIA/cccl/pull/13253) |
| CCCL: `linalg::conjugated` / `conjugate_transposed` silently do not conjugate `std::complex`, `thrust::complex` or user complex types. | issue [#13258](https://github.com/NVIDIA/cccl/issues/13258), fix PR [#13259](https://github.com/NVIDIA/cccl/pull/13259) |
| CCCL: `cuda::std::ilogb` returns `INT_MIN` and `logb` a constant for every subnormal `float`, `double`, `__half` and `__nv_bfloat16`, on host and device. Because of it, `complex<float>` division by a subnormal returns 0. | issue [#13264](https://github.com/NVIDIA/cccl/issues/13264), fix PR [#13265](https://github.com/NVIDIA/cccl/pull/13265), [Part 6](#part-6-fifth-pass-cmath-complex-bit-and-numeric) |
| CCCL: `complex` division overflows to `inf` when the dividend is large: about 3% of random `complex<__half>` divisions, and `complex<float>` cases such as a quotient of 7e14. The fix gives 0 spurious `inf` and at most 2 eps. | issue [#13268](https://github.com/NVIDIA/cccl/issues/13268), fix PR [#13269](https://github.com/NVIDIA/cccl/pull/13269) |
| CCCL: three argument `cuda::std::hypot` returns `inf` for `float` results near 2e19 (7.1M of the x = y = z inputs in [1e18, 2^64)), and 0 for `double` subnormals. | issue [#13266](https://github.com/NVIDIA/cccl/issues/13266), fix PR [#13267](https://github.com/NVIDIA/cccl/pull/13267) (**merged**) |
| CCCL: host `cuda::std::fma` for `__half` / `__nv_bfloat16` rounds twice (311 and 17341 wrong results in 20M triples); the device is exact. | issue [#13262](https://github.com/NVIDIA/cccl/issues/13262), fix PR [#13263](https://github.com/NVIDIA/cccl/pull/13263) (**merged**) |
| cuSOLVER: `sytrf` (legacy `cusolverDnDsytrf` and the new `cusolverDnXsytrf` / `Xhetrf`) returns `info = 0` for exactly singular matrices: a 1x1 zero matrix, and lower-fill cases at n = 127, 128, 255. CUDA 13.3 and 13.5.1. | NVIDIA bug 7243558, [Part 8](#part-8-cuda-math-libraries-cusolver-cufft-curand-133-vs-1351) |
| cuSOLVER: `cusolverDnDgesvdaStridedBatched` returns NaN singular values with `info = 0` once an entry reaches about 1.3e154 (well-conditioned matrix; the Gram matrix overflows), and drops the smallest ones below about 1e-161. The float version is fine. | NVIDIA bug 7243563, [Part 8](#part-8-cuda-math-libraries-cusolver-cufft-curand-133-vs-1351) |
| CCCL: `fp64mp2` `sinpi` / `cospi` wrong for large arguments on the host and ignore the low limb on host and device. | issue [#13289](https://github.com/NVIDIA/cccl/issues/13289), fix PR [#13284](https://github.com/NVIDIA/cccl/pull/13284) |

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

# Part 5: fourth pass (`<random>`, `linalg`, `numeric_limits`)

Run on 13 December 2026 against CCCL `main` at b8e7d1d, `branch/3.6.x` and the CCCL 3.5 headers in CUDA 13.5.
Every problem below reproduces on all three unless noted. Each fix PR adds a libcu++ test that passes on host and
device in C++17 and C++20 and fails with the old header.

## Reported

| Issue | Where | Reproducer |
|---|---|---|
| `linear_congruential_engine`: with `m == 0` (modulus 2^w, e.g. Numerical Recipes or MMIX constants) `discard()` and `seed(seed_seq&)` compute `% 0`. Host: SIGFPE. Device: no error, `discard(1000)` then `operator()` gives 1015568748 instead of 3200001012. Also `operator()` overflows when `a * x + c` does not fit and Schrage does not apply (`a = 10^18 - 1, c = 10^18 - 3, m = 10^18 + 9`: 366338920820244328 instead of 208), and `discard()` overflows for 64-bit `m > 2^32`. In review, a reader (lingquan11) and CodeRabbit pointed out one more pre-existing case: the "power of two" test was really "even", so even moduli such as `2^63 + 2` also used wrapping arithmetic. The PR fixes that too. 14 of 28 checks against exact 128-bit arithmetic fail on `branch/3.6.x`; all pass with the PR, with and without `__int128`. | issue [#13249](https://github.com/NVIDIA/cccl/issues/13249), fix PR [#13250](https://github.com/NVIDIA/cccl/pull/13250) | `src/e28/lcg_issue_repro.cu`, `src/e28/random_host.cpp`, `src/e28/lcg_perf.cpp` |
| `generate_canonical` returns exactly 1.0 for about one draw in 2^25 (`float`, 32-bit engine), so `exponential`, `weibull`, `gamma`, `fisher_f` and `extreme_value` return `inf` (12 in 2^28 `exponential<float>` draws with `philox4x32`). The fix returns the largest value below 1, as libstdc++ does; the counts drop to 0. | issue [#13252](https://github.com/NVIDIA/cccl/issues/13252), fix PR [#13253](https://github.com/NVIDIA/cccl/pull/13253) | `src/e28/canonical_issue_repro.cpp`, `src/e28/dist_edges.cpp` |
| `linalg::conjugated` / `conjugate_transposed` call the qualified `cuda::std::conj` instead of the ADL `conj` the standard specifies, so `std::complex`, `thrust::complex` and user complex types are not conjugated, and real `__half` / `__nv_bfloat16` mdspans get `complex` elements. | issue [#13258](https://github.com/NVIDIA/cccl/issues/13258), fix PR [#13259](https://github.com/NVIDIA/cccl/pull/13259) | `src/e28/linalg_conj.cpp`, `src/e28/linalg_conj_real.cu` |
| `philox_engine` with a word size other than 32 or 64 gives wrong output (the fallback multiply-high assumes the product wraps at 2^w), and `discard()` loses a carry when a counter word gets `max() + 1` added. `philox4x32` / `philox4x64` are not affected; 7 of 16 custom engines failed against an independent C++26 reference. | issue [#13247](https://github.com/NVIDIA/cccl/issues/13247), fix PR [#13248](https://github.com/NVIDIA/cccl/pull/13248) | `src/e28/philox_issue_repro.cpp`, `src/e28/philox_ref10000.cpp` |
| `linalg::transposed` does not compile for any layout except `layout_left`, `layout_right` and `layout_stride` (typos `__extents_type` / `__mapping` in the generic path, and no `__mapping` for `layout_transpose`), including `cuda::layout_stride_relaxed`. | issue [#13256](https://github.com/NVIDIA/cccl/issues/13256), fix PR [#13257](https://github.com/NVIDIA/cccl/pull/13257) | `src/e28/linalg_transposed.cpp` |
| `numeric_limits` for `__nv_fp8_e4m3`, `e5m2`, `e8m0`, `__nv_fp6_e2m3`, `e3m2`, `__nv_fp4_e2m1`: `min_exponent` and `max_exponent` are one less than the definition (two for `e5m2` `min_exponent`) and `min_exponent10` uses `floor` instead of `ceil`; `__half` and `__nv_bfloat16` are right. 16 wrong constants, found by enumerating every encoding. | issue [#13251](https://github.com/NVIDIA/cccl/issues/13251) | `src/e28/narrow_limits.cu`, `src/e28/limits_issue_repro.cu` |
| `cuda::fpemu`: `__int2double`, `__uint2double`, `__ll2double`, `__ull2double`, `__float2double` are declared twice with only the return type different, so every call is ambiguous; the docs for `fp64emu_low` say "up to half the mantissa bits" while 24-bit arithmetic loses about 29 (2^30.7 ulp measured for `a * b`). | issue [#13254](https://github.com/NVIDIA/cccl/issues/13254) | `src/e24/probe_int2double.cu`, `results/e24_acc_fix.txt` |
| The new `__float128` overloads exist only in the host pass below SM100, so host code in a `.cu` file that calls `cuda::std::remainder(__float128, __float128)` compiles for `sm_100` but not for `sm_86` (`main` only; not released). | issue [#13255](https://github.com/NVIDIA/cccl/issues/13255) | `src/e28/f128_host_pass.cu` |
| The documented macro `CCCL_DISABLE_INT128_SUPPORT` breaks `#include <cuda/std/cmath>` in host-only x86-64 GCC builds: x86 `long double` needs a 128-bit storage type (5 errors, `static_assert` "Unsupported floating point format"). nvcc builds are fine. Found while testing the no-`__int128` path of #13250. | issue [#13260](https://github.com/NVIDIA/cccl/issues/13260) | `scripts/lcg_perf2.sh` |

Already fixed upstream: in CCCL 3.5 (CUDA 13.5) `cuda::std::copy` and `copy_n` into a `std::vector` iterator do not compile on the host (`seed_seq::param(v.begin())` hits it), because the unwrapped pointer is returned without rewrapping. `branch/3.6.x` and `main` rewrap it.

## Checked, no problem found

| Area | What was checked | Result |
|---|---|---|
| `cuda::pcg64` | 10000 outputs against an independent PCG XSL RR 128/64 (the documented 10000th value matches), 4 seeds, 300 `discard` cases; the `__pcg_uint128_fallback` class against `unsigned __int128` for 200000 random operand pairs | correct (`results/e28_pcg_bij_main.txt`) |
| `cuda::random_bijection` / Feistel bijection | permutation of `[0, n)` for 15 sizes up to 3M and every power of two from 2^8 to 2^24, small index types, range checks up to n = 2^64 - 1 | correct |
| 14 `cuda::std` distributions | chi-square against the exact pmf (binomial up to t = 5e9, poisson up to 1e13, geometric, negative binomial), mean and variance z-scores for the continuous ones, 4M draws each with `philox4x64` | consistent with theory (`results/e28_dist_stats_main*.txt`) |
| `seed_seq` | `generate` and `param` against libstdc++ for 7 input lengths x 10 output lengths | identical |
| `submdspan` | 72000 random slice combinations (index, `full_extent`, pair, `strided_slice` with extent 0 and stride above the extent) on rank-3 `layout_left`, `layout_right`, `layout_stride`, every element checked | correct |

# Part 6: fifth pass (`<cmath>`, `<complex>`, `<bit>`, `<numeric>`)

Run on 13 December 2026 against CCCL `main` at b8e7d1d. Exhaustive sweeps where the input space allows it,
otherwise 2^20 to 2^30 random inputs, always on host and device, against binary128 (`libquadmath`) or naive
integer references. Each fix PR adds a libcu++ test that passes on host and device in C++17 and C++20 and fails
with the old header.

## Reported

| Issue | Where | Reproducer |
|---|---|---|
| `cuda::std::fma` for `__half` and `__nv_bfloat16` on the host computes in `float` and rounds again: 311 (`__half`) and 17341 (`__nv_bfloat16`) of 20M random triples are wrong, the device gives 0. The PR rounds to odd in `double`, so the result is correctly rounded; 0 and 0 after. In review, CodeRabbit noted that `fma(inf, 1, 1)` raised FE_INVALID in the new helper; fixed. | issue [#13262](https://github.com/NVIDIA/cccl/issues/13262), fix PR [#13263](https://github.com/NVIDIA/cccl/pull/13263) | `src/e29/fma16.cu`, `src/e29/fma16_issue_repro.cpp` |
| `ilogb` returns `INT_MIN` and `logb` returns `min_exponent - 2` for every subnormal `float`, `double`, `__half`, `__nv_bfloat16` (`ilogb(FLT_TRUE_MIN)` should be -149). All 16,777,214 `float` subnormals are wrong on host and device. On compilers without constexpr `bit_cast`, `logb` also returns 0 for every \|x\| < 1. `complex` division scales by `logb`, so `complex<float>(3e-44, 4e-44) / complex<float>(1e-44, 0)` is (0, 0). | issue [#13264](https://github.com/NVIDIA/cccl/issues/13264), fix PR [#13265](https://github.com/NVIDIA/cccl/pull/13265) | `src/e29/ilogb_issue_repro.cu`, `src/e29/ilogb_sweep.cu`, `src/e29/complex_div_cases.cu` |
| Three argument `hypot` scales only beyond 2^(max_exponent/2), so three squares just below that overflow: `hypot(1.1e19f, 1.1e19f, 1.1e19f)` and `hypot(1e154, 1e154, 1e154)` are `inf`. The upward scale is too small for `double` subnormals, so `hypot(DBL_TRUE_MIN, 0, 0)` is 0. The code comes from libc++, which has the same thresholds. After the fix: 0 spurious `inf`, at most 1.46 ulp. | issue [#13266](https://github.com/NVIDIA/cccl/issues/13266), fix PR [#13267](https://github.com/NVIDIA/cccl/pull/13267) (**merged**) | `src/e29/hypot3.cu`, `src/e29/hypot3_sweep.cu` |
| `complex` `operator/` scales only the divisor (C Annex G example), so a large or tiny dividend overflows or turns subnormal. In random sweeps: 3254 spurious `inf` in 2^20 `complex<float>` divisions, 458 for `double`, 30205 (about 3%) for `complex<__half>`, 3910 for `__nv_bfloat16`; worst error 6.4e6 eps (`float`). libstdc++/libgcc get the same inputs right. The PR also scales the dividend: 0 spurious `inf`, at most 2 eps. It also fixes `__constexpr_scalbn`, whose constant evaluation branch was off by a factor of 2 (hidden because the errors cancelled). | issue [#13268](https://github.com/NVIDIA/cccl/issues/13268), fix PR [#13269](https://github.com/NVIDIA/cccl/pull/13269) | `src/e29/complex_divmul.cu`, `src/e29/complex_half.cu`, `src/e29/gcc_cdiv.cpp` |

Also found again: `exp(complex<double>)` loses about \|Re z\|/1.4 ulp (512 eps at Re z = 709). That is #13229, reported in an earlier pass.

## Checked, no problem found

| Area | What was checked | Result |
|---|---|---|
| 33 unary `cuda::std` math functions on `__half` and `__nv_bfloat16` | all 65536 inputs each, host and device | within 1 ulp, exact functions exact; only `logb` was wrong (#13264) |
| `bit_compress`, `bit_expand`, `bit_reverse`, `bit_repeat`, `clmul`, `widening_clmul` | 8 and 16-bit operand pairs exhaustive on the device (2^32), 32, 64 and 128-bit with dense and sparse masks, host and device, against naive bit loops | correct (`results/e29_bits_main.txt`) |
| 18 `complex<float>` / `complex<double>` functions (`exp` ... `atanh`, `abs`, `arg`) | 2^17 to 2^18 inputs per range against `__complex128`, host and device | at most 3.1 eps, apart from double `exp` (#13229) (`results/e29_complex_main.txt`) |
| `complex<__half>` / `complex<__nv_bfloat16>` `*`, `abs`, `exp`, `log`, `sqrt` | 2^20 random operands | at most 1.1 eps |
| `gcd`, `lcm` with mixed signedness, integer and floating `midpoint`, `saturating_add/sub/mul/div/cast` | 8-bit pairs exhaustive, 2^24 random pairs otherwise, host and device | correct (`results/e29_numeric_misc_main.txt`) |
| `isnan`, `isinf`, `isfinite`, `isnormal`, `fpclassify`, `signbit` for `fp8_e4m3`, `e5m2`, `ue5m3`, `e8m0`, `fp6_e2m3`, `e3m2`, `fp4_e2m1` | every encoding, host and device | correct (`results/e29_fp8_classify_main.txt`) |
| `fast_mod_div`, `ilog10`, `to_chars` / `from_chars` (integers), `div_overflow`, `mul_overflow`, `lerp` | code review of the algorithms (rounding increments, overflow guards, device PTX paths) | no defect found |
| `cub::DeviceRadixSort` / `DeviceSegmentedRadixSort` `SortPairs`, ascending and descending | documented `-0.0 == +0.0` with stable order, for `float`, `double`, `__half`, `__nv_bfloat16`, n from 100 to 4M | as documented: input order kept, key bits unchanged (`results/e29_radix_zero_main.txt`) |
| `cub::DeviceHistogram::HistogramEven` with `float` / `double` samples | every `float` in [0.0625, 1] and [0.1, 0.7], plus 64 ulps around every bin edge, against exact rational binning | only samples within about 1 ulp of a bin edge differ (e.g. 165 of 129129 near-edge samples for 1000 bins), which is float rounding of `(s - lower) * scale`; not reported (`results/e29_hist_even_main.txt`) |


# Part 7: sixth pass (`cuda/fpmp`, CUB argmin/argmax, small atomics, review follow-ups)

Run on 14 December 2026 against CCCL `main` at a79a155. `cuda/fpmp` (the double-float and double-double
types `fp32mp2` / `fp64mp2`) is only in `main`, not in the CCCL that ships with CUDA 13.5.

## Reported

| Problem | Where | Reproducer |
|---|---|---|
| `fp64mp2` `sinpi`, `cospi`, `sincospi` added both limbs into one `double`. On the host they computed `sin(x * pi)`, which is wrong once `pi * x` is large: `sinpi(2^53)` = -0.89, `cospi(1e17)` = -0.53. On host and device the parity and fraction held by the low limb were lost: `cospi` of 2^53 + 1, held as (2^53, 1), is +1 on the device instead of -1. Accuracy was that of a `double` (about 2^-34 relative next to integers). The PR splits each limb exactly and uses the double-double sin/cos kernel: at most 3.6u^2 (u = 2^-53) from 2^-1070 to 2^1022 against binary128, host and device bit-identical. Device cost goes from 0.64 to 4.6 ms for 2^22 arguments, the same as `fp64mp2` `sin`. Partly listed in #12550 (host values at integers and at `DBL_MAX`). | fix PR [#13284](https://github.com/NVIDIA/cccl/pull/13284) | `src/e30/fpmp_sinpi_points.cu`, `src/e30/fpmp_sinpi_sweep.cu`, `src/e30/sinpi_bench.cu` |

Review follow-ups on earlier PRs: #13267 (`hypot`) was merged. #13257 failed Clang CI on a sign comparison in the new
test (fixed in 3fd3b4d). #13248 had host-only `constexpr` helpers called from device code (nvcc #20013-D, fixed in
99c5de5). On #13269 the maintainer replaced the retry with scaling to the top of the range (b0ea2dd); a divisor with a
zero component can still flush a subnormal dividend component, `(2^1023, 2^-1074) / (2^-1022, 0)` gives `(inf, 0)`
instead of `(inf, 2^-52)`; a direct `(a / c, b / c)` branch was offered in the thread.

## Checked, no problem found

| Area | What was checked | Result |
|---|---|---|
| `cuda::fp32mp2` / `fp64mp2` math (46 functions) | random sweeps against binary128, host and device | `fp32mp2` within its documented bounds; `fp64mp2` functions documented as `double` fallbacks reach `double` accuracy only, as documented (`results/e30_fpmp_main.txt`) |
| `fp64mp2` `sin`, `cos`, `tan` next to multiples of pi/2 (m up to 2^19, offsets from 2^-50) | 2^17 arguments each, both signs, host and device | at most 2.7u^2 (sin, cos) and 4.4u^2 (tan), inside the documented 2.9u^2 and 6.9u^2 (`results/e30_fpmp_sincos_*.txt`) |
| `cub::DeviceReduce` `ArgMin`, `ArgMax`, `ArgMinMax` | ±inf, extremes and ties at n = 1 to 3M, and n = 2^31 + 5 and 3e9 through iterators | correct (`results/e30_argminmax_main.txt`) |
| `cuda::atomic_ref<__half>` / `<__nv_bfloat16>` add, sub, min, max, exchange, CAS | host, global and shared memory | correct; `fetch_min` / `fetch_max` with a NaN already stored follow the same rule as `float` (`results/e30_atomic_half_main.txt`) |
| `cuda::std::inplace_vector` | differential fuzz against `std::vector`, 300 seeds, capacities 1, 8 and 33, ASan and UBSan | no mismatch, no leaked object |


# Part 8: CUDA math libraries (cuSOLVER, cuFFT, cuRAND), 13.3 vs 13.5.1

Run on 14 December 2026. The libraries that ship with CUDA 13.3 (installed) against those of CUDA 13.5.1 (redistributable
archives, sha256 verified, nothing installed system-wide): cuSOLVER 12.2.6.9 vs 12.4.2.4, cuFFT 12.3.0.29 vs 12.5.0.65,
cuRAND 10.4.3 vs 10.4.5. Each test binary is built once and run against both versions with `LD_LIBRARY_PATH`.

On the same day NVIDIA answered bug 7236709 (Part 1): they reproduced the cuBLAS 13.11 Inf to NaN regression and passed it
to the cuBLAS team.

## Reported

| Problem | Where | Reproducer |
|---|---|---|
| `cusolverDnDsytrf` returns `info = 0` for exactly singular symmetric matrices, although D has an exact zero on its diagonal (documented: `info = i > 0` when D(i,i) is exactly zero). A 1x1 zero matrix gives 0 for both fills; `diag(1..127)` with D(64,64) = 0 gives 0 with the lower fill and 64 with the upper; random matrices with a zero row and column give 0 with the lower fill at n = 127, 128 and 255. The new 64-bit `cusolverDnXsytrf` and `Xhetrf` (new in cuSOLVER 12.4) give the same `info`. Same in CUDA 13.3 and 13.5.1. | NVIDIA bug 7243558 | `src/e31/repro_sytrf.cu`, `src/e31/sytrf_singular.cu` |
| `cusolverDnDgesvdaStridedBatched` forms A^T A without scaling A. For `2^k * diag(1..16)` (condition number 16) it returns NaN singular values with `status = 0` and `info = 0` from k = 508 (entries 1.3e154) on, and `info = 12` with the smallest singular values 0 from k = -540 (entries 4e-162) down. `gesvd` is exact at every k, and `SgesvdaStridedBatched` scales exactly from 2^-120 to 2^120. Same in CUDA 13.3 and 13.5.1. | NVIDIA bug 7243563 | `src/e31/repro_gesvda.cu`, `src/e31/gesvda_scale.cu` |

## Checked, no problem found

| Area | What was checked | Result |
|---|---|---|
| cuSOLVER dense routines under scaling | `syevd`, `syevdx`, `syevj`, `syevjBatched`, `gesvd`, `gesvdj`, `gesvdjBatched`, `gesvdp`, `geqrf`, `potrf`, `getrf`, `Xgeev` on `2^k * A`, k from -1000 to 1000 (double) and -120 to 120 (float) | scale exactly apart from `gesvdaStridedBatched` (reported) and float subnormal effects at 2^-120 (`results/e31_cusolver_scale.txt`) |
| New in cuSOLVER 12.4: `Xsytrf` + `Xsytrs`, `Xhetrf` + `Xhetrs`, `XsygvStridedBatched` | 25 sizes up to 1000, both fills, `lda > n`, zero-diagonal and singular inputs, S/D/C/Z; `XsygvStridedBatched` for 10 sizes, batches 1, 3, 17, an indefinite B in one batch member | solves within 21 eps backward error; singular cases as in bug 7243558; `XsygvStridedBatched` residual at most 5 eps for itype 1 and the bad B reported per batch member; itype 2 and 3 return `CUSOLVER_STATUS_NOT_SUPPORTED` (`results/e31_cusolver_new.txt`) |
| cuFFT C2C, R2C, C2R (float) and Z2Z | every n from 1 to 2048 and 20 large sizes up to 4194301 (primes, prime powers, 2^20 + 1), against Z2Z and Z2Z against a `long double` naive DFT for n up to 1024 | identical errors in 12.3 and 12.5; float at most 3.8e-7 * log2 n, Z2Z at most 7.3e-16 * log2 n (`results/e31_cufft_*.txt`) |
| cuRAND host API | 9 generators x 5 orderings x 10 distributions, 2^20 values each, both versions | bitwise identical between 10.4.3 and 10.4.5, every uniform in (0, 1], offsets honoured where supported (`results/e31_curand_*.txt`). MTGP32, MT19937 and PHILOX accept an odd `n` for the normal distributions although the docs ask for an even one; they write exactly `n` values, so not reported (`results/e31_curand_odd.txt`). |

## Part 9: cuSOLVER info and range checks, two more CCCL PRs (16 Dec 2026)

* getrf / potrf info contract: Dgetrf, Sgetrf, Zgetrf, Xgetrf, Dpotrf, Spotrf, Zpotrf, Xpotrf (with and without pivoting, both fills), DpotrfBatched and cublasDgetrfBatched, n = 1 to 2049, a zero column (getrf) or a zero row and column (potrf) at the first, middle and last position, plus controls. 6,020 checks per CUDA version, no mismatch in CUDA 13.3 or 13.5.1. `src/e32/info_sweep.cu`, `results/e32_info_13.3.txt`, `results/e32_info_13.5.1.txt`.
* syevdx / Xsyevdx / sygvdx with range V: an eigenvalue of multiplicity 3 that lies exactly at vu is dropped (meig = 3 instead of 6) for n = 1000 (double) and n = 513 (float), although the range is documented as (vl, vu]. Reference LAPACK (dsyevx, dsyevr, dsygvx) returns all 6. 20 of 20,880 cases fail, identically in CUDA 13.3 and 13.5.1. Reported as NVIDIA bug 7251600. `src/e32/evdx_range.cu`, `src/e32/repro_evdx.cu`, `src/e32/repro_evdx_form.cu`, `results/e32_evdx_*.txt`.
* CCCL: PR #13348 (numeric_limits min_exponent / max_exponent / min_exponent10 for the FP8, FP6 and FP4 types, fixes #13251) and PR #13349 (long double without __int128 in host-only builds, fixes #13260; 14 of 195 public headers failed host-only with `CCCL_DISABLE_INT128_SUPPORT`).
* NVIDIA reproduced bugs 7237002 (on native Windows as well, not only WSL2), 7237239 and 7243563. Merged in CCCL on 14 Dec 2026: #13267, #13263, #13257, #13250, #13265, #13230 and #13269.

## Part 10: more cuSOLVER range/index checks and clean sweeps (16 Dec 2026)

* cusolverSp csrlsv* singularity index: the device routine `cusolverSpDcsrlsvchol` reports a 1-based singularity index (k+1, up to n) for an exactly singular matrix, while `csrlsvcholHost`, `csrlsvqr`, `csrlsvqrHost` and `csrlsvluHost` report the 0-based index k, for the same zero-based CSR input. For a zero pivot in the last row the device value is n, not a valid row index. Identical in CUDA 13.3 and 13.5.1. Reported as NVIDIA bug 7256455. `src/e33/sp_singular.cu`, `src/e33/repro_sp_chol.cu`, `results/e33_sp_*.txt`.
* simd math vs scalar: every `cuda::std::simd` math function checked element-by-element, bitwise (NaN == NaN), against the scalar `cuda::std` function over 24 edge values (zeros, inf, NaN, min, denorm_min, max, lowest, assorted finites), float and double, C++17 and C++20, host and device. No mismatch. `src/e33/simd_vs_scalar.pass.cpp`.
* cuSOLVER gesvdr (randomized SVD) scaling: Xgesvdr with rank 10, p 4, 2 iterations on 2^k * diag(1..16). The approximation error is the expected randomized-SVD error and is bit-identical across k from 2^-600 to 2^700, so gesvdr does not have the Gram-matrix overflow that gesvdaStridedBatched has (bug 7243563). `src/e33/gesvdr_scale.cu`, `results/e33_gesvdr_*.txt`.

## Part 11: cusolverDnDsyevd returns wrong eigenvectors for small-norm clustered matrices (16 Dec 2026)

High-value, silent correctness bug. `cusolverDnDsyevd` (divide-and-conquer symmetric eigensolver, jobz = vectors), and `cusolverDnDsyevdx`, return eigenvectors that are not orthonormal for symmetric matrices with clustered or repeated eigenvalues whose norm is below about 2^-470. status is CUSOLVER_STATUS_SUCCESS and info is 0; the eigenvalues are correct, only the eigenvectors are wrong. Reported as NVIDIA bug 7256576.

Proof needs no reference library:
* Scale invariance. Eigenvectors of A and s*A are identical; multiplying by a power of two is exact. syevd gives ||V^T V - I|| = 7e-15 at scale 1 and 2.8e-6 for the same matrix scaled by 2^-500.
* `cusolverDnDsyevj` (Jacobi) on the identical 2^-500 matrix gives ||V^T V - I|| = 1.4e-14, so the problem is solvable; only the divide-and-conquer path fails.

Threshold about 2^-470 to 2^-490; below 2^-500 fully broken. The error grows as the cluster tightens, up to order 1 (measured 3.0 at n=32 for a near-multiple-of-identity). Distinct spectra are fine at every scale. Identical in CUDA 13.3 (cuSOLVER 12.2.6.9) and 13.5.1 (12.4.2.4). Likely an absolute (not relative) deflation tolerance in the D&C path.

Files: `src/e33/repro_evd.cu` (deterministic minimal reproducer), `src/e33/evec_scale.cu` (scale sweep, several spectra and sizes), `src/e33/evec_localize.cu` (syevd vs syevj), `src/e33/evec_residual.cu` (residual and orthogonality over random matrices); results in `results/e33_evec_*.txt`.

Also this session, no finding: `src/e33/gesvdr_scale.cu` (randomized SVD scales correctly), `src/e33/simd_vs_scalar.pass.cpp` (simd math matches scalar bitwise). `src/e33/emu_shapes.cu` and `src/e33/fft_real.cu` are work in progress (build fixes pending).

* Scope of bug 7256576: the same failure hits the whole divide-and-conquer family at 2^-500, all with orth 2.83e-6 and status/info 0: Xsyevd (64-bit API), Zheevd (complex Hermitian), and Dsygvd (generalized, B=I). Shared D&C core. `src/e33/evec_variants.cu`, `results/e33_evec_variants.txt`.

## Part 12: characterization of bug 7256576, plus clean sweeps (16 Dec 2026)

* The syevd eigenvector bug is specific to small matrix NORM, not small eigenvalue GAPS. At norm ~1, near-degenerate eigenvalues (pair gaps from 1e-2 down to 1e-16 and exactly 0) keep orthogonality ~6e-15 in syevd. So the deflation threshold is absolute in the matrix magnitude, not relative to the gap. `src/e33/evec_gap.cu`, `results/e33_evec_gap.txt`.
* No finding, cuFFT real transforms: D2Z forward vs naive DFT and D2Z->Z2D round-trip over 70 sizes (odd, prime, highly composite, batched, 2D). Errors are the expected O(eps log N); a million-point prime round-trip is 6e-9. `src/e33/fft_real.cu`, `results/e33_fft_real.txt`.
* No finding, cuBLAS FP64 fixed-point emulation: 192 cases across shapes, all four transpose combinations and mantissa bit counts (default, 53, 40, 26) match native cublasDgemm within tolerance. `src/e33/emu_shapes.cu`, `results/e33_emu_shapes.txt`.
## Part 13: more clean sweeps around the small-norm theme (16 Dec 2026)

No finding in any of these; all documented so the small-norm eigenvector bug (7256576) is shown to be specific, not a broad cuSOLVER collapse:
* SVD singular vectors: gesvd (QR) and gesvdj (Jacobi) keep ||U^T U - I|| and ||V^T V - I|| at ~1e-14 for a clustered matrix scaled down to 2^-520. The SVD path does not share the D&C deflation bug. `src/e33/svd_scale.cu`.
* Iterative-refinement solvers: cusolverDnDDgesv and cusolverDnDSgesv solve A x = b to relerr ~1e-16 across scales 2^-520..2^500 (DSgesv correctly falls back to double, iter<0, when single precision cannot represent the scaled data). `src/e33/irs_solve.cu`.
* Symmetric indefinite solve: cusolverDnXsytrf + cusolverDnXsytrs on well-conditioned indefinite matrices, 240 cases over size, scale and fill, relerr <= 1e-9, no failure (CUDA 13.5.1; Xsytrf is new in 12.4, not in 13.3). The sytrf issue is only the info flag (bug 7243558), not the solve. `src/e33/sytrf_solve.cu`.
## Part 14: batched Jacobi and cuBLASLt epilogues clean (16 Dec 2026)

* syevjBatched: the batched Jacobi eigensolver keeps ||V^T V - I|| ~ 1e-14 on the small-norm clustered matrix at 2^0, 2^-480, 2^-500 and 2^-520. Like unbatched syevj it does not have the divide-and-conquer bug (7256576); so syevj / syevjBatched is a correct workaround. `src/e33/evec_batched.cu`.
* cuBLASLt matmul epilogue fusion: DEFAULT, BIAS, RELU_BIAS and GELU_BIAS over 7 shapes, FP32, match a manual reference. GELU is the tanh approximation (0.044715 cubic form), not the erf form; with the tanh reference all 28 cases agree to < 1e-5. No bug. `src/e33/lt_epilogue.cu`.
## Part 15: structural / conformance perspectives (17 Dec 2026)

Two new perspectives, both clean:
* cuSPARSE representation equivalence: the same sparse operator via CSR vs COO, and via the transpose flag vs an explicitly transposed CSR, give identical SpMV results (48 checks over shapes and densities, max rel diff < 1e-12). `src/e34/sparse_equiv.cu`.
* libcu++ device complex transcendentals vs the host C++ standard library: exp, log, sqrt, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, asinh, acosh, atanh over a 1500-point grid match to < 1e-12 (0 mismatches). The 66 differences at special values are all cases where C Annex G leaves the sign of a zero/infinity unspecified, so both are conformant. `src/e34/complex_conform.cu`.

Inconclusive (not reported): `src/e34/geev_residual.cu` returns CUSOLVER_STATUS_INVALID_VALUE for n >= 16 with my parameterization; most likely an Xgeev API usage issue on my side rather than a library bug, so not filed.
## Part 16: polar-SVD and Cholesky bound the eigenvector bug (18 Dec 2026)

Two sharp tests sharing the same root cause as bug 7256576 (an absolute, non-scaling deflation tolerance), both clean on 13.3 and 13.5.1:
* `src/e34/gesvdp_scale.cu` - cusolverDnXgesvdp (polar-decomposition SVD) on the flagship SPD matrix scaled by 2^k down to 2^-520. U and V stay orthonormal to ~1e-14 and singular values stay correct at every scale, so the polar-SVD path does NOT inherit the small-norm deflation bug. It joins gesvd (QR) and gesvdj (Jacobi) as a safe path.
* `src/e34/potrf_scale.cu` - cusolverDnXpotrf (Cholesky) on the same well-conditioned SPD matrix scaled to 2^-540. info stays 0 and ||L L^T - A||/||A|| stays at machine precision, so the positive-definiteness check scales with the norm rather than using an absolute tolerance.

Net: the non-scaling-tolerance defect behind 7256576 is isolated to the symmetric divide-and-conquer eigensolver (syevd / syevdx / Xsyevd and its complex and generalized variants); the SVD and Cholesky paths are correct at tiny norm.
## Part 17: bug 7256576 minimized and characterized (18 Dec 2026)

Tightened the flagship eigenvector bug from the original n=32 case to a far stronger minimal reproducer and pinned its triggering conditions. Identical on CUDA 13.3 (cuSOLVER 12206) and 13.5.1 (12402), RTX 3070 (sm_86). Trigger needs BOTH repeated eigenvalues and a small matrix norm; syevj (Jacobi) stays correct throughout.

* `src/e35/repro_min8.cu` - self-contained 8x8 reproducer. A = Q diag({1,1,1,2,2,2,3,3}) Q^T with Q = I - (2/n) ones ones^T; all entries are multiples of 1/16 so the matrix and its 2^-490 scaling are bit-exact. cusolverDnDsyevd returns ||V^T V - I|| ~ 0.63 with status=success and info=0 (a silent, catastrophic wrong result) at scale 2^-490, while the same matrix at scale 1 and cusolverDnDsyevj at 2^-490 both give ~1e-15.
* `src/e35/minimal_evd.cu` - the sweep behind the characterization:
  * Minimum size: n=7 is the smallest that triggers; n=8 is the most severe (orth ~0.37 to 0.63). Severity decreases as n grows (n=64 ~1e-13, n=128 clean), so this is a small-matrix defect.
  * Threshold: at n=8, orthonormality is intact for scale >= 2^-480, onset at 2^-485, fully broken at 2^-490 and below.
  * Degeneracy: repeated eigenvalues break; all-distinct eigenvalues and the scaled identity are both clean. The defect is the divide-and-conquer deflation of repeated eigenvalues using an absolute tolerance that collapses once the whole-matrix norm falls below ~2^-480.

This bounds the earlier Part 15/16 result: the non-scaling-tolerance defect is specific to the symmetric divide-and-conquer eigensolver, and now has a 7x7/8x8 silent reproducer rather than a 1000x1000 one.
## Part 18: NEW bug - Xgesvdp inherits the deflation defect (18 Dec 2026)

Correcting Part 16: that gesvdp/potrf sweep used DISTINCT eigenvalues (i/3.0), which is not the trigger. Re-run with the real trigger (REPEATED singular values + small norm), cusolverDnXgesvdp (polar-decomposition SVD) IS affected, a second silent wrong result in a different public API.

* `src/e35/repro_gesvdp8.cu` - self-contained 8x8. A = Q diag({1,1,1,2,2,2,3,3}) Q^T. At scale 1, Xgesvdp gives ||U^T U - I|| = ||V^T V - I|| ~ 8e-16. At 2^-490 it returns ~0.025 for both, with status=success and info=0 (silent, non-orthonormal left and right singular vectors). cusolverDnDgesvdj on the same matrix is ~1e-15.
* `src/e35/svd_repeated.cu` - sweep: gesvdp breaks at n=8 (~2.5e-2) and n=32 (~1.4e-6), clean by n=256 (same small-n severity pattern as syevd); gesvdj is clean throughout. Identical on CUDA 13.3 (12206) and 13.5.1 (12402).

Root cause: gesvdp computes a polar decomposition then an eigendecomposition of the SPD factor; that eigenstep is the same symmetric divide-and-conquer whose repeated-eigenvalue deflation (bug 7256576) collapses below norm ~2^-480. So the SAFE SVD paths are gesvdj (Jacobi) and gesvd (QR); gesvdp is NOT safe with repeated singular values at small norm. potrf (no deflation) remains unaffected. Open question for NVIDIA: whether the CUDA 13.6 fix for 7256576 also covers the gesvdp path.
## Part 19: blast-radius map of the deflation defect (18 Dec 2026)

Applied the minimal repeated-eigenvalue + small-norm trigger (8x8 and 32x32, 2^-490) across the cuSOLVER symmetric/Hermitian eigen APIs. Identical on CUDA 13.3 (12206) and 13.5.1 (12402). `src/e35/blast_radius.cu`.

Affected (silent: status=success, info=0, orth ~0.37 at n=8 and ~1.6e-6 at n=32):
* cusolverDnDsyevd, cusolverDnDsyevdx (range=all), cusolverDnDsygvd (generalized, B=I), cusolverDnZheevd (complex Hermitian), and cusolverDnXgesvdp (polar-decomposition SVD, via its SPD eigenstep).

Clean on the same input:
* cusolverDnDsyevj and syevjBatched (Jacobi), cusolverDnDgesvd (QR) and cusolverDnDgesvdj (Jacobi SVD), cusolverDnDpotrf (Cholesky).

One root cause (divide-and-conquer deflation of repeated eigenvalues with an absolute tolerance), one family of affected public APIs plus the SVD routine that calls it internally. The Jacobi routines and gesvd/potrf are the safe paths.
## Part 20: independent-channel probes (18 Dec 2026)

Probed areas outside the deflation bug class for genuinely independent defects. Results:
* QR (`src/e35/qr_scale.cu`): cusolverDnDgeqrf + cusolverDnDorgqr keep ||Q^T Q - I|| ~ 1e-15 at every scale down to 2^-520 (n=8..256). Clean; Householder QR has no deflation to break.
* cuBLAS FP64 emulation (`src/e35/emu_adversarial.cu`): EAGER strategy vs native Dgemm gives bit-identical results (0 difference) for both uniform and wide-dynamic-range inputs, i.e. the fixed-point emulation path does not engage on this GPU (sm_86) at these sizes. Inconclusive here, not a defect.
* cusolverDnXgeev (`src/e35/geev_diag.cu`): bufferSize returns CUSOLVER_STATUS_INVALID_VALUE for all n with this parameterization, so the earlier INVALID_VALUE is a caller-side parameter issue, not a library bug. Not reported.

Net: the deflation bug class (Parts 17-19) remains the only real defect found; QR/Cholesky/IRS and the other probed paths are clean or out of reach on this setup.
## Part 21: SVD-path map completed (18 Dec 2026)

`src/e35/gesvdr_repeated.cu`: cusolverDnXgesvdr (randomized SVD) keeps its rank-k U and V orthonormal (~1e-15) with repeated singular values at 2^-490 (n=32..256), identical on 13.3 and 13.5.1. Clean. So among the SVD routines only gesvdp (polar) is affected by the deflation defect; gesvd (QR), gesvdj (Jacobi) and gesvdr (randomized) are all safe. This completes the cuSOLVER dense-routine map for this bug class.
## Part 22: different code paths probed (18 Dec 2026) - all clean

Checked code paths OUTSIDE the deflation bug class, for genuinely independent defects. All clean on 13.3 and 13.5.1.
* Batched LU (`src/e35/batched_lu.cu`): cublasDgetrfBatched + cublasDgetrsBatched vs single cuSOLVER getrf/getrs. Residuals ~5e-16, batch self-consistency exactly 0 (identical inputs give identical outputs), batched-vs-single ~1e-17.
* potrf uplo-invariance (`src/e35/misc_invariants.cu`): factoring an SPD matrix as LOWER (L L^T) and UPPER (U^T U) both reconstruct A to ~3e-16.
* Matrix inverse via getrf+getrs(I): ||A * inv(A) - I|| ~ 2e-15.

Net: every path outside the symmetric divide-and-conquer deflation class is clean. That defect (Parts 17-19, now spanning syevd/syevdx/sygvd/Zheevd/gesvdp) remains the only real bug found in this project.
## Part 23: CUB (CCCL 3.7) correctness sweep - clean (18 Dec 2026)

Entered CUB (`src/e35/cub_sweep.cu`, built against the CCCL 3.7 source clone, CUB_VERSION 300700). Checked core device primitives against exact integer invariants at awkward sizes (1, 2, tile boundaries 31/32/33, 1023/1024/1025, 2047/2048, 4096, 65535/65536, 1e5, 1e6):
* DeviceReduce::Sum of ones == n; DeviceScan::ExclusiveSum of ones == 0..n-1; DeviceRadixSort::SortKeys of a descending array == ascending; DeviceSegmentedReduce::Sum with empty and non-empty segments == segment sizes.

All pass (fails=0). Not covered (out of reach / low yield on 8 GB sm_86): num_items > 2^31, exotic key/op/type combinations, decoupled-look-back stress. Core CUB is clean here.