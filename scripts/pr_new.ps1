param([string]$since = "2026-12-14T08:00:00Z", [string]$list = "13284,13269,13265,13263,13259,13257,13253,13250,13248,13234,13232,13230,13220,13212,13209,13204,13289")
$prs = $list -split ',' | ForEach-Object { [int]$_ }
foreach ($n in $prs) {
  $items = @()
  $items += (gh api "repos/NVIDIA/cccl/issues/$n/comments?since=$since&per_page=50" | ConvertFrom-Json) | ForEach-Object { [pscustomobject]@{t=$_.created_at; u=$_.user.login; k="c"; b=$_.body} }
  $items += (gh api "repos/NVIDIA/cccl/pulls/$n/comments?since=$since&per_page=50" | ConvertFrom-Json) | ForEach-Object { [pscustomobject]@{t=$_.created_at; u=$_.user.login; k="r:$($_.path):$($_.line)"; b=$_.body} }
  $items += (gh api "repos/NVIDIA/cccl/pulls/$n/reviews?per_page=50" | ConvertFrom-Json) | Where-Object { $_.submitted_at -gt $since } | ForEach-Object { [pscustomobject]@{t=$_.submitted_at; u=$_.user.login; k="R:$($_.state)"; b=$_.body} }
  $items = $items | Where-Object { $_.u -ne "egeboy35" -and $_.t -gt $since } | Sort-Object t
  if ($items) {
    "=== #$n"
    foreach ($i in $items) { $b = ($i.b -replace "\s+", " "); if ($b.Length -gt 400) { $b = $b.Substring(0, 400) + "..." }; "{0} {1} {2}: {3}" -f $i.t, $i.u, $i.k, $b }
  }
}
