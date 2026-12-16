$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 12: characterization of bug 7256576, plus clean sweeps (16 Dec 2026)

* The syevd eigenvector bug is specific to small matrix NORM, not small eigenvalue GAPS. At norm ~1, near-degenerate eigenvalues (pair gaps from 1e-2 down to 1e-16 and exactly 0) keep orthogonality ~6e-15 in syevd. So the deflation threshold is absolute in the matrix magnitude, not relative to the gap. ``src/e33/evec_gap.cu``, ``results/e33_evec_gap.txt``.
* No finding, cuFFT real transforms: D2Z forward vs naive DFT and D2Z->Z2D round-trip over 70 sizes (odd, prime, highly composite, batched, 2D). Errors are the expected O(eps log N); a million-point prime round-trip is 6e-9. ``src/e33/fft_real.cu``, ``results/e33_fft_real.txt``.
* No finding, cuBLAS FP64 fixed-point emulation: 192 cases across shapes, all four transpose combinations and mantissa bit counts (default, 53, 40, 26) match native cublasDgemm within tolerance. ``src/e33/emu_shapes.cu``, ``results/e33_emu_shapes.txt``.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 12: bug 7256576 is small-norm specific (not small-gap); cuFFT-real and FP64-emulation sweeps clean

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e33 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error"
git -C $r log --oneline -3
