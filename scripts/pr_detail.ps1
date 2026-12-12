$p = gh pr view 13221 -R NVIDIA/cccl --json title,state,body,files,author | ConvertFrom-Json
"#13221 [$($p.state)] by $($p.author.login): $($p.title)"
"files: $(($p.files | % { "$($_.path) (+$($_.additions)/-$($_.deletions))" }) -join ', ')"
($p.body -replace '<!--[\s\S]*?-->', '').Trim().Substring(0, [Math]::Min(600, ($p.body -replace '<!--[\s\S]*?-->', '').Trim().Length))
"===== CodeRabbit review on #13220"
$rv = gh api repos/NVIDIA/cccl/pulls/13220/reviews | ConvertFrom-Json
foreach ($r in $rv) {
  $b = $r.body -replace '<!--[\s\S]*?-->', '' -replace '<[^>]+>', ''
  $b = ($b -split "`n" | ? { $_.Trim() -ne '' -and $_ -notmatch 'coderabbit|Prompt for AI|```' }) -join "`n"
  $b.Substring(0, [Math]::Min(2500, $b.Length))
}
