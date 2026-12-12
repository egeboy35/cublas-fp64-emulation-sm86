foreach ($n in $args) {
  "===== PR #$n"
  $r = gh api "repos/NVIDIA/cccl/pulls/$n/comments" | ConvertFrom-Json
  foreach ($c in $r) { $b = $c.body; if ($b.Length -gt 1500) { $b = $b.Substring(0,1500) }; "-- inline $($c.user.login) $($c.path):$($c.line)"; $b }
  $rv = gh api "repos/NVIDIA/cccl/pulls/$n/reviews" | ConvertFrom-Json
  foreach ($c in $rv) { $b = $c.body; if ($b.Length -gt 1200) { $b = $b.Substring(0,1200) }; "-- review $($c.user.login) $($c.state)"; $b }
  $ic = gh api "repos/NVIDIA/cccl/issues/$n/comments" | ConvertFrom-Json
  foreach ($c in $ic) { $b = $c.body -replace '<!--[\s\S]*?-->', ''; if ($b.Length -gt 800) { $b = $b.Substring(0,800) }; "-- comment $($c.user.login)"; $b }
}
