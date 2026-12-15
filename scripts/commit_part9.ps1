$r = "C:\Users\egeme\cuda135-lab\repo"
Get-Content "$r\scripts\readme_part9.md" -Raw | Add-Content "$r\README.md" -NoNewline
$msg = @"
Part 9: cuSOLVER info and range checks, NVIDIA bug 7251600, CCCL #13348 and #13349

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
"@
git -C $r add README.md src/e32 results scripts
git -C $r -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -m $msg
git -C $r log --oneline -1
git -C $r -c credential.helper= -c "credential.helper=!gh auth git-credential" push 2>&1 | Select-String "->|rejected|error"
git -C $r status -sb | Select-Object -First 1
