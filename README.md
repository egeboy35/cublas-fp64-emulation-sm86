# cuBLAS FP64 emulation on a GeForce RTX 3070 Laptop GPU (sm_86)

cuBLAS can run DGEMM through fixed-point emulation (Ozaki scheme) on INT8 tensor cores.
On this GPU the default `PERFORMANT` strategy never selects emulation, while `EAGER`
makes DGEMM 7 to 10 times faster with a smaller error than native FP64.

## Setup

| Item | Value |
|---|---|
| GPU | GeForce RTX 3070 Laptop GPU, compute capability 8.6, 8 GB |
| Driver | 621.47 (R620), Windows 11 + WSL2 Ubuntu 26.04.1 |
| Toolkit used to build | CUDA 13.3.1, nvcc 13.3.73 |
| cuBLAS tested | 13.6.0.2 (ships with CUDA 13.3) · 13.11.0.59 (CUDA 13.5.1): see below |
| Power | AC, Windows "Balanced" plan; SM clock varied 930 to 1995 MHz between runs |

Ratios below come from interleaved runs (native, emulated, native, ...), one cuBLAS handle per
configuration. Absolute GFLOPS depend on laptop clocks and should not be compared across machines.

## Results with cuBLAS 13.6.0.2

**1. The default strategy never emulates on sm_86.** Plain `cublasDgemm`, n=4096:

| Environment | Median time | Kernel (Nsight Systems, n=2048) |
|---|---|---|
| none | 505 to 513 ms | `cutlass_80_tensorop_d884gemm` |
| `CUBLAS_EMULATE_DOUBLE_PRECISION=1` | 506 to 510 ms | same |
| `...=1` + `CUBLAS_EMULATION_STRATEGY=performant` | 505 to 547 ms | same |
| `...=1` + `CUBLAS_EMULATION_STRATEGY=eager` | 70 to 71 ms | `cublasLt_fused_imma_dgemm_kernel_sm80` |

At n=8192: 4.7 to 4.9 s native vs 0.66 s eager. `cublasGemmEx` with
`CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` and the default strategy also stays native (605 ms vs 71 ms).

**2. Speed and accuracy with a 1 GiB user workspace** (10 interleaved rounds):

| n | Native | Emulated, dynamic | Speedup | Max error native | Max error emulated |
|---|---|---|---|---|---|
| 2048 | 66.4 ms | 7.2 ms | 9.1x | 2.78 | 0.16 |
| 4096 | 515.4 ms | 51.9 ms | 10.0x | 2.76 | 0.10 |

Timing from `emu_check2`. Error from `emu_bench` (same sizes, uniform data): 2000 sampled entries
against an 80-bit `long double` reference, normalized by sum |a_ik b_kj|, in units of 2^-53.

**3. Silent fallbacks to native FP64** (no error code; visible only in timing):

- Entries scaled by 2^k, k uniform in [-e, e], n=1024: e <= 10 emulates (4.8 to 5.5x), e >= 12 falls back.
- A single Inf or NaN in A makes the whole call fall back, also with `CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE`.
- A max mantissa bit count set on a handle stays in effect after switching back to dynamic mode;
  if the dynamic framework needs more bits, the call falls back (about 10x slower).

**4. Fixed mantissa mode trades accuracy for speed.** n=4096, uniform data: 23 bits runs 41x faster
than native with FP32-level error; 55 bits runs 10.7x faster with FP64-level error. With a wide exponent
range (e=32), 55 bits gives a max error of 142.9 vs 28.3 for native.

**5. Not a finding:** results were bitwise identical over 20 runs, with and without a user workspace.

## Results with cuBLAS 13.11.0.59 (CUDA 13.5.1)

Pending. CUDA 13.5.1 notes say binned exponent span is now on by default for fixed-point emulation,
which may change result 3.

## Reproduce

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -o emu_bench   src/emu_bench.cu   -lcublas   # size and mantissa sweep
nvcc -O3 -std=c++17 -arch=sm_86 -o emu_check2  src/emu_check2.cu  -lcublas   # interleaved timing, special values
nvcc -O3 -std=c++17 -arch=sm_86 -o dgemm_plain src/dgemm_plain.cu -lcublas   # env-var only, no API changes
./emu_bench 4096 0 0 6
./emu_check2 4096 10
CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager ./dgemm_plain 4096 5
```

`scripts/ab_cublas.sh <libdir> <tag>` reruns everything against another libcublas without rebuilding.
Raw outputs are in `results/`.
