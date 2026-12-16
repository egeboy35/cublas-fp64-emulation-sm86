$r = "C:\Users\egeme\cuda135-lab\repo"
$add = @"

## Part 15: structural / conformance perspectives (17 Dec 2026)

Two new perspectives, both clean:
* cuSPARSE representation equivalence: the same sparse operator via CSR vs COO, and via the transpose flag vs an explicitly transposed CSR, give identical SpMV results (48 checks over shapes and densities, max rel diff < 1e-12). ``src/e34/sparse_equiv.cu``.
* libcu++ device complex transcendentals vs the host C++ standard library: exp, log, sqrt, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, asinh, acosh, atanh over a 1500-point grid match to < 1e-12 (0 mismatches). The 66 differences at special values are all cases where C Annex G leaves the sign of a zero/infinity unspecified, so both are conformant. ``src/e34/complex_conform.cu``.

Inconclusive (not reported): ``src/e34/geev_residual.cu`` returns CUSOLVER_STATUS_INVALID_VALUE for n >= 16 with my parameterization; most likely an Xgeev API usage issue on my side rather than a library bug, so not filed.
"@
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
Part 15: cuSPARSE representation equivalence and libcu++ complex conformance both clean

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e34 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error"
git -C $r log --oneline -1
