$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 20: independent-channel probes (18 Dec 2026)

Probed areas outside the deflation bug class for genuinely independent defects. Results:
* QR (``src/e35/qr_scale.cu``): cusolverDnDgeqrf + cusolverDnDorgqr keep ||Q^T Q - I|| ~ 1e-15 at every scale down to 2^-520 (n=8..256). Clean; Householder QR has no deflation to break.
* cuBLAS FP64 emulation (``src/e35/emu_adversarial.cu``): EAGER strategy vs native Dgemm gives bit-identical results (0 difference) for both uniform and wide-dynamic-range inputs, i.e. the fixed-point emulation path does not engage on this GPU (sm_86) at these sizes. Inconclusive here, not a defect.
* cusolverDnXgeev (``src/e35/geev_diag.cu``): bufferSize returns CUSOLVER_STATUS_INVALID_VALUE for all n with this parameterization, so the earlier INVALID_VALUE is a caller-side parameter issue, not a library bug. Not reported.

Net: the deflation bug class (Parts 17-19) remains the only real defect found; QR/Cholesky/IRS and the other probed paths are clean or out of reach on this setup.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 20: independent probes - QR clean, FP64 emulation does not engage on sm_86, Xgeev INVALID_VALUE is caller-side

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e35 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error|fatal"
git -C $r log --oneline -1
