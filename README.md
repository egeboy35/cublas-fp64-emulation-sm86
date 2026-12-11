# cuBLAS FP64 emulation on a GeForce RTX 3070 Laptop GPU (sm_86): cuBLAS 13.6 vs 13.11 (CUDA 13.5.1)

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
