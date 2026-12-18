$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 21: SVD-path map completed (18 Dec 2026)

``src/e35/gesvdr_repeated.cu``: cusolverDnXgesvdr (randomized SVD) keeps its rank-k U and V orthonormal (~1e-15) with repeated singular values at 2^-490 (n=32..256), identical on 13.3 and 13.5.1. Clean. So among the SVD routines only gesvdp (polar) is affected by the deflation defect; gesvd (QR), gesvdj (Jacobi) and gesvdr (randomized) are all safe. This completes the cuSOLVER dense-routine map for this bug class.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 21: gesvdr (randomized SVD) clean - only gesvdp affected among SVD paths; cuSOLVER dense map complete

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e35 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error|fatal"
git -C $r log --oneline -1
