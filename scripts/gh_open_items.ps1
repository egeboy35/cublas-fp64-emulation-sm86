foreach ($n in 13250,13248,13234,13232,13230,13220,13212,13209,13204) {
  $p = gh api repos/NVIDIA/cccl/pulls/$n | ConvertFrom-Json
  "=== #{0} mergeable={1} state={2} {3}" -f $n, $p.mergeable, $p.mergeable_state, $p.title
  $c = gh api repos/NVIDIA/cccl/pulls/$n/comments | ConvertFrom-Json
  foreach ($x in $c) {
    $b = ($x.body -replace "<[^>]+>", "" -replace "\s+", " ")
    $addressed = $b -match "Addressed in commit"
    if ($x.user.login -ne "egeboy35" -and -not $addressed -and -not $x.in_reply_to_id) {
      $replies = @($c | Where-Object { $_.in_reply_to_id -eq $x.id }).Count
      "  OPEN? {0} {1} replies={2}: {3}" -f $x.user.login, $x.path, $replies, $b.Substring(0, [Math]::Min(350, $b.Length))
    }
  }
  $ic = gh api repos/NVIDIA/cccl/issues/$n/comments | ConvertFrom-Json
  foreach ($x in $ic) {
    if ($x.user.login -notlike "*bot*" -and $x.user.login -ne "egeboy35") {
      $b = ($x.body -replace "\s+", " ")
      "  comment {0} {1}: {2}" -f $x.created_at, $x.user.login, $b.Substring(0, [Math]::Min(300, $b.Length))
    }
  }
}
