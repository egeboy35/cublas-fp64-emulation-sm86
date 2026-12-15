"===== #13259 coderabbit inline"
$rc = gh api "repos/NVIDIA/cccl/pulls/13259/comments?per_page=100" | ConvertFrom-Json
$rc | Where-Object { $_.user.login -like "coderabbit*" -and $_.created_at -ge "2026-12-14T20:00:00Z" } | ForEach-Object {
  "id=$($_.id) line=$($_.line)"
  ($_.body -replace '<[^>]+>', '' -replace '(?s)<!--.*?-->', '') -split "`n" | Where-Object { $_.Trim() -ne '' } | Select-Object -First 60
}
"===== #13220 comments"
$c = gh api "repos/NVIDIA/cccl/issues/13220/comments?per_page=100" | ConvertFrom-Json
$c | Where-Object { $_.created_at -ge "2026-12-15T00:00:00Z" } | ForEach-Object { "--- $($_.user.login) $($_.created_at)"; $_.body }
"===== #13220 reviews"
$rv = gh api "repos/NVIDIA/cccl/pulls/13220/reviews" | ConvertFrom-Json
$rv | ForEach-Object { "$($_.user.login) $($_.state) $($_.submitted_at)" }
"===== #13254 comments"
$c2 = gh api "repos/NVIDIA/cccl/issues/13254/comments?per_page=100" | ConvertFrom-Json
$c2 | ForEach-Object { "--- $($_.user.login) $($_.created_at)"; $_.body }
"===== #13254 events"
$ev = gh api "repos/NVIDIA/cccl/issues/13254/timeline?per_page=100" | ConvertFrom-Json
$ev | Where-Object { $_.created_at -ge "2026-12-15T00:00:00Z" } | ForEach-Object { "$($_.event) $($_.actor.login) $($_.created_at) $($_.source.issue.number) $($_.label.name)" }
