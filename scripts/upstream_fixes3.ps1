foreach ($b in 'branch/3.5.x', 'branch/3.6.x') {
  $x = gh api "repos/NVIDIA/cccl/compare/main...$b" | ConvertFrom-Json
  "$b merge-base $($x.merge_base_commit.sha.Substring(0,10)) $($x.merge_base_commit.commit.committer.date) $(($x.merge_base_commit.commit.message -split "`n")[0])"
}
foreach ($b in 'branch/3.5.x', 'branch/3.6.x') {
  "== backport PRs into $b"
  gh pr list -R NVIDIA/cccl --state all --base $b --limit 200 --json number,title,state | ConvertFrom-Json | ? { $_.title -match 'overflow|from_chars|ipow|fast_mod|fpemu' } | % { "#$($_.number) $($_.state) $($_.title)" }
}
"== #12995"
$p = gh pr view 12995 -R NVIDIA/cccl --json title,body,labels,mergedAt | ConvertFrom-Json
"$($p.title) merged $($p.mergedAt) labels=$(($p.labels | % name) -join ',')"
$p.body.Substring(0, [Math]::Min(1200, $p.body.Length))
