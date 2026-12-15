$since = [datetime]"2026-12-13T18:30:00Z"
"=== PRs"
$prs = gh search prs --repo NVIDIA/cccl --author egeboy35 --limit 40 --sort updated --json number,title,state,updatedAt,commentsCount | ConvertFrom-Json
foreach ($p in $prs) {
  "{0} {1} c={2} {3} {4}" -f $p.number, $p.state, $p.commentsCount, $p.updatedAt, $p.title.Substring(0, [Math]::Min(70, $p.title.Length))
}
"=== new activity since $since (issues + PRs, all authors except me)"
$nums = @($prs | ForEach-Object { $_.number }) + @(13214,13217,13218,13229,13231,13233,13247,13249,13251,13252,13254,13255,13256,13258,13260,13262,13264,13266,13268)
foreach ($n in ($nums | Sort-Object -Unique)) {
  $c = gh api "repos/NVIDIA/cccl/issues/$n/comments" | ConvertFrom-Json
  foreach ($x in $c) {
    if ([datetime]$x.created_at -gt $since -and $x.user.login -ne "egeboy35") {
      $b = ($x.body -replace "<[^>]+>", "" -replace "\s+", " ")
      "#{0} comment {1} {2}: {3}" -f $n, $x.created_at, $x.user.login, $b.Substring(0, [Math]::Min(400, $b.Length))
    }
  }
  $rc = gh api "repos/NVIDIA/cccl/pulls/$n/comments" 2>$null | ConvertFrom-Json
  foreach ($x in $rc) {
    if ([datetime]$x.created_at -gt $since -and $x.user.login -ne "egeboy35") {
      $b = ($x.body -replace "<[^>]+>", "" -replace "\s+", " ")
      "#{0} inline {1} {2} {3}: {4}" -f $n, $x.created_at, $x.user.login, $x.path, $b.Substring(0, [Math]::Min(500, $b.Length))
    }
  }
  $rv = gh api "repos/NVIDIA/cccl/pulls/$n/reviews" 2>$null | ConvertFrom-Json
  foreach ($x in $rv) {
    if ($x.submitted_at -and [datetime]$x.submitted_at -gt $since -and $x.user.login -ne "egeboy35") {
      $b = ($x.body -replace "<[^>]+>", "" -replace "\s+", " ")
      "#{0} review {1} {2} {3}: {4}" -f $n, $x.submitted_at, $x.user.login, $x.state, $b.Substring(0, [Math]::Min(300, $b.Length))
    }
  }
}
