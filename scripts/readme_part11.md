
## Part 11: cusolverDnDsyevd returns wrong eigenvectors for small-norm clustered matrices (16 Dec 2026)

High-value, silent correctness bug. `cusolverDnDsyevd` (divide-and-conquer symmetric eigensolver, jobz = vectors), and `cusolverDnDsyevdx`, return eigenvectors that are not orthonormal for symmetric matrices with clustered or repeated eigenvalues whose norm is below about 2^-470. status is CUSOLVER_STATUS_SUCCESS and info is 0; the eigenvalues are correct, only the eigenvectors are wrong. Reported as NVIDIA bug 7256576.

Proof needs no reference library:
* Scale invariance. Eigenvectors of A and s*A are identical; multiplying by a power of two is exact. syevd gives ||V^T V - I|| = 7e-15 at scale 1 and 2.8e-6 for the same matrix scaled by 2^-500.
* `cusolverDnDsyevj` (Jacobi) on the identical 2^-500 matrix gives ||V^T V - I|| = 1.4e-14, so the problem is solvable; only the divide-and-conquer path fails.

Threshold about 2^-470 to 2^-490; below 2^-500 fully broken. The error grows as the cluster tightens, up to order 1 (measured 3.0 at n=32 for a near-multiple-of-identity). Distinct spectra are fine at every scale. Identical in CUDA 13.3 (cuSOLVER 12.2.6.9) and 13.5.1 (12.4.2.4). Likely an absolute (not relative) deflation tolerance in the D&C path.

Files: `src/e33/repro_evd.cu` (deterministic minimal reproducer), `src/e33/evec_scale.cu` (scale sweep, several spectra and sizes), `src/e33/evec_localize.cu` (syevd vs syevj), `src/e33/evec_residual.cu` (residual and orthogonality over random matrices); results in `results/e33_evec_*.txt`.

Also this session, no finding: `src/e33/gesvdr_scale.cu` (randomized SVD scales correctly), `src/e33/simd_vs_scalar.pass.cpp` (simd math matches scalar bitwise). `src/e33/emu_shapes.cu` and `src/e33/fft_real.cu` are work in progress (build fixes pending).
