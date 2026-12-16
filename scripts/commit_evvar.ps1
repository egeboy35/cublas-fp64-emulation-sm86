$r = "C:\Users\egeme\cuda135-lab\repo"
$add = "`n* Scope of bug 7256576: the same failure hits the whole divide-and-conquer family at 2^-500, all with orth 2.83e-6 and status/info 0: Xsyevd (64-bit API), Zheevd (complex Hermitian), and Dsygvd (generalized, B=I). Shared D&C core. ``src/e33/evec_variants.cu``, ``results/e33_evec_variants.txt``.`n"
Add-Content "$r\README.md" -Value $add -NoNewline
$msg = @"
syevd eigenvector bug also affects Xsyevd, Zheevd and Dsygvd (scope of NVIDIA bug 7256576)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e33 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error"
git -C $r log --oneline -1
