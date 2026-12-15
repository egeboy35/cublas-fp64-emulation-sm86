param([int]$n, [string]$who = "miscco")
$c = gh api repos/NVIDIA/cccl/pulls/$n/comments | ConvertFrom-Json
foreach ($x in $c) { if ($x.user.login -like "$who*") { "----- {0} line {1} id {2}" -f $x.path, $x.line, $x.id; $x.diff_hunk.Split("`n") | Select-Object -Last 6; "-- body:"; $x.body } }
