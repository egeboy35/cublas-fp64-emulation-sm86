$p = gh pr view 12995 -R NVIDIA/cccl --json author,title,files,comments,closingIssuesReferences | ConvertFrom-Json
"author: $($p.author.login)"
"files: $(($p.files | % path) -join ', ')"
"closes: $(($p.closingIssuesReferences | % number) -join ',')"
foreach ($c in $p.comments) { $b = $c.body; if ($b.Length -gt 300) { $b = $b.Substring(0,300) }; "-- $($c.author.login): $b" }
"== open issues mentioning add_overflow"
gh issue list -R NVIDIA/cccl --state all --search "add_overflow" --limit 10 --json number,title,state | ConvertFrom-Json | % { "#$($_.number) $($_.state) $($_.title)" }
