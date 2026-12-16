$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 13: more clean sweeps around the small-norm theme (16 Dec 2026)

No finding in any of these; all documented so the small-norm eigenvector bug (7256576) is shown to be specific, not a broad cuSOLVER collapse:
* SVD singular vectors: gesvd (QR) and gesvdj (Jacobi) keep ||U^T U - I|| and ||V^T V - I|| at ~1e-14 for a clustered matrix scaled down to 2^-520. The SVD path does not share the D&C deflation bug. ``src/e33/svd_scale.cu``.
* Iterative-refinement solvers: cusolverDnDDgesv and cusolverDnDSgesv solve A x = b to relerr ~1e-16 across scales 2^-520..2^500 (DSgesv correctly falls back to double, iter<0, when single precision cannot represent the scaled data). ``src/e33/irs_solve.cu``.
* Symmetric indefinite solve: cusolverDnXsytrf + cusolverDnXsytrs on well-conditioned indefinite matrices, 240 cases over size, scale and fill, relerr <= 1e-9, no failure (CUDA 13.5.1; Xsytrf is new in 12.4, not in 13.3). The sytrf issue is only the info flag (bug 7243558), not the solve. ``src/e33/sytrf_solve.cu``.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 13: SVD vectors, IRS solvers and symmetric-indefinite solve all clean across scale

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e33 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error"
git -C $r log --oneline -1
