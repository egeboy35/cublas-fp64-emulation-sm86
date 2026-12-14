param([string]$runs = "49236934737,49239676353,49241289549,49243521150")
foreach ($run in ($runs -split ',')) {
  $all = @(); $page = 1
  do {
    $r = gh api "repos/NVIDIA/cccl/actions/runs/$run/jobs?per_page=100&page=$page&filter=latest" | ConvertFrom-Json
    $all += $r.jobs; $page++
  } while ($r.jobs.Count -eq 100)
  $failed = $all | Where-Object { $_.conclusion -eq "failure" }
  "=== run $run : $($all.Count) jobs, $($failed.Count) failed"
  $failed | Select-Object -First 6 | ForEach-Object { "  {0} | {1}" -f $_.id, $_.name }
}
