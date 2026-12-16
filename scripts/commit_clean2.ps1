$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 14: batched Jacobi and cuBLASLt epilogues clean (16 Dec 2026)

* syevjBatched: the batched Jacobi eigensolver keeps ||V^T V - I|| ~ 1e-14 on the small-norm clustered matrix at 2^0, 2^-480, 2^-500 and 2^-520. Like unbatched syevj it does not have the divide-and-conquer bug (7256576); so syevj / syevjBatched is a correct workaround. ``src/e33/evec_batched.cu``.
* cuBLASLt matmul epilogue fusion: DEFAULT, BIAS, RELU_BIAS and GELU_BIAS over 7 shapes, FP32, match a manual reference. GELU is the tanh approximation (0.044715 cubic form), not the erf form; with the tanh reference all 28 cases agree to < 1e-5. No bug. ``src/e33/lt_epilogue.cu``.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 14: syevjBatched and cuBLASLt epilogue fusion both clean

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e33 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error"
git -C $r log --oneline -1
