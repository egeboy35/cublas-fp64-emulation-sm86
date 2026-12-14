param([string]$job)
$f = "$env:TEMP\ci_$job.log"
if (!(Test-Path $f) -or (Get-Item $f).Length -lt 1000) { gh api --allow-escape-sequences "repos/NVIDIA/cccl/actions/jobs/$job/logs" > $f }
Select-String -Path $f -Pattern "Standard Error:" -Context 0,6 | Select-Object -First 2 | ForEach-Object { $_.Context.PostContext | ForEach-Object { $l = $_; if ($l.Length -gt 300) { $l = $l.Substring(0, 300) }; $l } }
Select-String -Path $f -Pattern "\.pass\.cpp.*(error|warning)" | Select-Object -First 4 | ForEach-Object { $l = $_.Line; if ($l.Length -gt 300) { $l = $l.Substring(0, 300) }; $l }
