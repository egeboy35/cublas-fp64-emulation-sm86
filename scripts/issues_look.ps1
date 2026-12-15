foreach ($n in 13260, 13255, 13251, 13214) {
  $i = gh api "repos/NVIDIA/cccl/issues/$n" | ConvertFrom-Json
  "===== #$n [$($i.state)] $($i.title)  assignees=$(($i.assignees | ForEach-Object login) -join ',') labels=$(($i.labels | ForEach-Object name) -join ',')"
  $c = gh api "repos/NVIDIA/cccl/issues/$n/comments?per_page=100" | ConvertFrom-Json
  $c | Where-Object { $_.user.login -ne 'github-actions[bot]' } | ForEach-Object { "--- $($_.user.login) $($_.created_at)"; $b = $_.body; if ($b.Length -gt 900) { $b.Substring(0,900) + ' ...' } else { $b } }
  $ev = gh api "repos/NVIDIA/cccl/issues/$n/timeline?per_page=100" | ConvertFrom-Json
  $ev | Where-Object { $_.event -eq 'cross-referenced' } | ForEach-Object { "xref: #$($_.source.issue.number) $($_.source.issue.state) $($_.source.issue.title) by $($_.source.issue.user.login)" }
}
