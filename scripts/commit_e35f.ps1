$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 22: different code paths probed (18 Dec 2026) - all clean

Checked code paths OUTSIDE the deflation bug class, for genuinely independent defects. All clean on 13.3 and 13.5.1.
* Batched LU (``src/e35/batched_lu.cu``): cublasDgetrfBatched + cublasDgetrsBatched vs single cuSOLVER getrf/getrs. Residuals ~5e-16, batch self-consistency exactly 0 (identical inputs give identical outputs), batched-vs-single ~1e-17.
* potrf uplo-invariance (``src/e35/misc_invariants.cu``): factoring an SPD matrix as LOWER (L L^T) and UPPER (U^T U) both reconstruct A to ~3e-16.
* Matrix inverse via getrf+getrs(I): ||A * inv(A) - I|| ~ 2e-15.

Net: every path outside the symmetric divide-and-conquer deflation class is clean. That defect (Parts 17-19, now spanning syevd/syevdx/sygvd/Zheevd/gesvdp) remains the only real bug found in this project.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 22: batched LU, potrf uplo-invariance, matrix inverse all clean - deflation class remains the only defect

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
Add-Content "$r\README.md" -Value "" -NoNewline
git -C $r add README.md src/e35 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error|fatal"
git -C $r log --oneline -1
