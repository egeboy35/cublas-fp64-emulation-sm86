param([string]$run = "49239030878")
$jobs = (gh api "repos/NVIDIA/cccl/actions/runs/$run/jobs?per_page=100&filter=latest" | ConvertFrom-Json).jobs
"total jobs: " + $jobs.Count
$jobs | Where-Object { $_.conclusion -eq "failure" } | ForEach-Object { "{0} | {1}" -f $_.id, $_.name }
