$r = "C:\Users\egeme\cuda135-lab\repo"
Get-Content "$r\scripts\readme_part10.md" -Raw | Add-Content "$r\README.md" -NoNewline
$msg = @"
Part 10: cusolverSp singularity index (NVIDIA bug 7256455), simd-vs-scalar and gesvdr clean sweeps

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e33 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error"
git -C $r log --oneline -1
