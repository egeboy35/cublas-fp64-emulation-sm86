foreach ($n in 13269,13267,13265,13263,13259,13257,13253,13250,13248,13234,13232,13230,13220,13212,13209,13204) {
  $p = gh api repos/NVIDIA/cccl/pulls/$n | ConvertFrom-Json
  $rv = gh api repos/NVIDIA/cccl/pulls/$n/reviews | ConvertFrom-Json
  $states = ($rv | Where-Object { $_.user.login -notlike "coderabbit*" } | ForEach-Object { $_.user.login + ":" + $_.state }) -join ","
  $runs = gh api "repos/NVIDIA/cccl/commits/$($p.head.sha)/check-runs" --jq '.check_runs | map(.conclusion // .status) | group_by(.) | map("\(.[0])=\(length)") | join(" ")' 2>$null
  "{0} {1} merge={2} head={3} reviews=[{4}] checks=[{5}]" -f $n, $p.state, $p.mergeable_state, $p.head.sha.Substring(0,8), $states, $runs
}
