foreach ($n in 13214, 13217, 13218, 13220, 13221, 12995, 13213) {
  $j = gh api "repos/NVIDIA/cccl/issues/$n" | ConvertFrom-Json
  $c = gh api "repos/NVIDIA/cccl/issues/$n/comments?per_page=50" | ConvertFrom-Json
  $human = $c | ? { $_.user.login -notmatch 'bot|github-actions' -and $_.created_at -gt '2026-12-12T01:00:00Z' }
  "#$n [$($j.state)] $($j.title.Substring(0, [Math]::Min(70, $j.title.Length))) | labels=$(($j.labels | % name) -join ',') | assignee=$(($j.assignees | % login) -join ',')"
  foreach ($h in $human) { $b = $h.body; if ($b.Length -gt 400) { $b = $b.Substring(0, 400) }; "    -- $($h.user.login) $($h.created_at): $b" }
}
foreach ($n in 13220, 13221) {
  $r = gh api "repos/NVIDIA/cccl/pulls/$n/reviews" | ConvertFrom-Json | ? { $_.user.login -notmatch 'bot' }
  foreach ($x in $r) { $b = $x.body; if ($b.Length -gt 300) { $b = $b.Substring(0, 300) }; "    review #$n $($x.user.login) $($x.state): $b" }
  $m = gh api "repos/NVIDIA/cccl/pulls/$n" | ConvertFrom-Json
  "    #$n merged=$($m.merged) state=$($m.state)"
}
