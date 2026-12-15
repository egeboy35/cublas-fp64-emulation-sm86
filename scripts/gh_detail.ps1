function clean($s) { ($s -replace "<[^>]+>", "" -replace "[ \t]+", " " -replace "(\r?\n){2,}", "`n").Trim() }
"=== #13257 inline (miscco)"
(gh api repos/NVIDIA/cccl/pulls/13257/comments | ConvertFrom-Json) | Where-Object { $_.user.login -eq "miscco" } | ForEach-Object { clean $_.body }
"=== #13269 miscco comment"
(gh api repos/NVIDIA/cccl/issues/13269/comments | ConvertFrom-Json) | Where-Object { $_.user.login -eq "miscco" } | ForEach-Object { clean $_.body }
"=== #13269 coderabbit inline"
(gh api repos/NVIDIA/cccl/pulls/13269/comments | ConvertFrom-Json) | Where-Object { $_.user.login -like "coderabbit*" } | ForEach-Object { $_.path; (clean $_.body).Substring(0, [Math]::Min(1500, (clean $_.body).Length)) }
"=== #13265 coderabbit review 2 (architecture)"
$rv = gh api repos/NVIDIA/cccl/pulls/13265/reviews | ConvertFrom-Json
$rv | Where-Object { $_.user.login -like "coderabbit*" } | ForEach-Object { $b = clean $_.body; $b.Substring(0, [Math]::Min(1800, $b.Length)); "-----" }
"=== heads"
foreach ($n in 13259,13263,13265,13267,13269) { $p = gh api repos/NVIDIA/cccl/pulls/$n | ConvertFrom-Json; "{0} head {1} mergeable_state={2}" -f $n, $p.head.sha.Substring(0,8), $p.mergeable_state }
