$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 16: polar-SVD and Cholesky bound the eigenvector bug (18 Dec 2026)

Two sharp tests sharing the same root cause as bug 7256576 (an absolute, non-scaling deflation tolerance), both clean on 13.3 and 13.5.1:
* ``src/e34/gesvdp_scale.cu`` - cusolverDnXgesvdp (polar-decomposition SVD) on the flagship SPD matrix scaled by 2^k down to 2^-520. U and V stay orthonormal to ~1e-14 and singular values stay correct at every scale, so the polar-SVD path does NOT inherit the small-norm deflation bug. It joins gesvd (QR) and gesvdj (Jacobi) as a safe path.
* ``src/e34/potrf_scale.cu`` - cusolverDnXpotrf (Cholesky) on the same well-conditioned SPD matrix scaled to 2^-540. info stays 0 and ||L L^T - A||/||A|| stays at machine precision, so the positive-definiteness check scales with the norm rather than using an absolute tolerance.

Net: the non-scaling-tolerance defect behind 7256576 is isolated to the symmetric divide-and-conquer eigensolver (syevd / syevdx / Xsyevd and its complex and generalized variants); the SVD and Cholesky paths are correct at tiny norm.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 16: gesvdp (polar-SVD) and potrf (Cholesky) clean at tiny norm, bounding bug 7256576

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e34 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error|fatal"
git -C $r log --oneline -1
