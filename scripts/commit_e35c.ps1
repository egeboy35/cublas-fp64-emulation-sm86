$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 19: blast-radius map of the deflation defect (18 Dec 2026)

Applied the minimal repeated-eigenvalue + small-norm trigger (8x8 and 32x32, 2^-490) across the cuSOLVER symmetric/Hermitian eigen APIs. Identical on CUDA 13.3 (12206) and 13.5.1 (12402). ``src/e35/blast_radius.cu``.

Affected (silent: status=success, info=0, orth ~0.37 at n=8 and ~1.6e-6 at n=32):
* cusolverDnDsyevd, cusolverDnDsyevdx (range=all), cusolverDnDsygvd (generalized, B=I), cusolverDnZheevd (complex Hermitian), and cusolverDnXgesvdp (polar-decomposition SVD, via its SPD eigenstep).

Clean on the same input:
* cusolverDnDsyevj and syevjBatched (Jacobi), cusolverDnDgesvd (QR) and cusolverDnDgesvdj (Jacobi SVD), cusolverDnDpotrf (Cholesky).

One root cause (divide-and-conquer deflation of repeated eigenvalues with an absolute tolerance), one family of affected public APIs plus the SVD routine that calls it internally. The Jacobi routines and gesvd/potrf are the safe paths.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 19: blast-radius map - syevd/syevdx/sygvd/Zheevd/gesvdp all affected; syevj/gesvd/gesvdj/potrf clean

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e35 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error|fatal"
git -C $r log --oneline -1
