param([int]$n, [string]$since = "2026-12-14T08:15:00Z")
$c = gh api "repos/NVIDIA/cccl/pulls/$n/comments?since=$since&per_page=50" | ConvertFrom-Json
foreach ($i in $c) {
  if ($i.user.login -eq "egeboy35") { continue }
  $b = $i.body -replace "<[^>]+>", "" -replace "(?s)<!--.*?-->", ""
  $b = ($b -split "`n" | Where-Object { $_ -notmatch "^\s*$" -and $_ -notmatch "Prompt for AI|fingerprinting|coderabbit" }) -join "`n"
  if ($b.Length -gt 2200) { $b = $b.Substring(0, 2200) + "..." }
  "### id=$($i.id) $($i.path):$($i.line) commit=$($i.commit_id.Substring(0,7))"
  $b
}
