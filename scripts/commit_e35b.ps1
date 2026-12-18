$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 18: NEW bug - Xgesvdp inherits the deflation defect (18 Dec 2026)

Correcting Part 16: that gesvdp/potrf sweep used DISTINCT eigenvalues (i/3.0), which is not the trigger. Re-run with the real trigger (REPEATED singular values + small norm), cusolverDnXgesvdp (polar-decomposition SVD) IS affected, a second silent wrong result in a different public API.

* ``src/e35/repro_gesvdp8.cu`` - self-contained 8x8. A = Q diag({1,1,1,2,2,2,3,3}) Q^T. At scale 1, Xgesvdp gives ||U^T U - I|| = ||V^T V - I|| ~ 8e-16. At 2^-490 it returns ~0.025 for both, with status=success and info=0 (silent, non-orthonormal left and right singular vectors). cusolverDnDgesvdj on the same matrix is ~1e-15.
* ``src/e35/svd_repeated.cu`` - sweep: gesvdp breaks at n=8 (~2.5e-2) and n=32 (~1.4e-6), clean by n=256 (same small-n severity pattern as syevd); gesvdj is clean throughout. Identical on CUDA 13.3 (12206) and 13.5.1 (12402).

Root cause: gesvdp computes a polar decomposition then an eigendecomposition of the SPD factor; that eigenstep is the same symmetric divide-and-conquer whose repeated-eigenvalue deflation (bug 7256576) collapses below norm ~2^-480. So the SAFE SVD paths are gesvdj (Jacobi) and gesvd (QR); gesvdp is NOT safe with repeated singular values at small norm. potrf (no deflation) remains unaffected. Open question for NVIDIA: whether the CUDA 13.6 fix for 7256576 also covers the gesvdp path.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 18: new silent bug in cusolverDnXgesvdp (repeated singular values + small norm), same root cause as 7256576; corrects Part 16

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e35 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error|fatal"
git -C $r log --oneline -1
