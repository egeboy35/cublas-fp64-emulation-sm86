foreach ($n in $args) {
  $j = gh issue view $n -R NVIDIA/cccl --json state,labels,assignees,comments,title | ConvertFrom-Json
  "== #$n $($j.title)"
  "state=$($j.state) labels=$(($j.labels | % name) -join ',') assignees=$(($j.assignees | % login) -join ',')"
  foreach ($c in $j.comments) {
    $b = $c.body; if ($b.Length -gt 700) { $b = $b.Substring(0,700) }
    "-- $($c.author.login) $($c.createdAt): $b"
  }
}
