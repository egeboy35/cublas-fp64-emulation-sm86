param([string]$job = "151480926315")
$f = "$env:TEMP\ci_$job.log"
gh api --allow-escape-sequences "repos/NVIDIA/cccl/actions/jobs/$job/logs" > $f
(Get-Item $f).Length
Select-String -Path $f -Pattern "error:|error :|FAILED:" | Select-Object -First 12 | ForEach-Object { $l = $_.Line; if ($l.Length -gt 400) { $l = $l.Substring(0, 400) }; $l }
