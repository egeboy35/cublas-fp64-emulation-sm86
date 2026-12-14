$prs = gh pr list -R NVIDIA/cccl --author egeboy35 --state all -L 25 --json number,state,reviewDecision,updatedAt,title | ConvertFrom-Json
foreach ($p in $prs) { "{0} {1} {2} {3} {4}" -f $p.number, $p.state, $p.reviewDecision, $p.updatedAt, $p.title.Substring(0, [Math]::Min(60, $p.title.Length)) }
