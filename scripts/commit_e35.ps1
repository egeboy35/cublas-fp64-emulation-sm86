$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 17: bug 7256576 minimized and characterized (18 Dec 2026)

Tightened the flagship eigenvector bug from the original n=32 case to a far stronger minimal reproducer and pinned its triggering conditions. Identical on CUDA 13.3 (cuSOLVER 12206) and 13.5.1 (12402), RTX 3070 (sm_86). Trigger needs BOTH repeated eigenvalues and a small matrix norm; syevj (Jacobi) stays correct throughout.

* ``src/e35/repro_min8.cu`` - self-contained 8x8 reproducer. A = Q diag({1,1,1,2,2,2,3,3}) Q^T with Q = I - (2/n) ones ones^T; all entries are multiples of 1/16 so the matrix and its 2^-490 scaling are bit-exact. cusolverDnDsyevd returns ||V^T V - I|| ~ 0.63 with status=success and info=0 (a silent, catastrophic wrong result) at scale 2^-490, while the same matrix at scale 1 and cusolverDnDsyevj at 2^-490 both give ~1e-15.
* ``src/e35/minimal_evd.cu`` - the sweep behind the characterization:
  * Minimum size: n=7 is the smallest that triggers; n=8 is the most severe (orth ~0.37 to 0.63). Severity decreases as n grows (n=64 ~1e-13, n=128 clean), so this is a small-matrix defect.
  * Threshold: at n=8, orthonormality is intact for scale >= 2^-480, onset at 2^-485, fully broken at 2^-490 and below.
  * Degeneracy: repeated eigenvalues break; all-distinct eigenvalues and the scaled identity are both clean. The defect is the divide-and-conquer deflation of repeated eigenvalues using an absolute tolerance that collapses once the whole-matrix norm falls below ~2^-480.

This bounds the earlier Part 15/16 result: the non-scaling-tolerance defect is specific to the symmetric divide-and-conquer eigensolver, and now has a 7x7/8x8 silent reproducer rather than a 1000x1000 one.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 17: minimal 8x8 reproducer and full characterization of bug 7256576 (repeated eigenvalues + small norm)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e35 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error|fatal"
git -C $r log --oneline -1
