param([string]$since = "2026-12-13T21:00:00Z")
$me = "egeboy35"
$S = [datetime]::Parse($since).ToUniversalTime()
function J($path) { (gh api --paginate $path | Out-String) -replace '\]\s*\[', ',' | ConvertFrom-Json }

"== issue/PR conversation comments"
$c = J "repos/NVIDIA/cccl/issues/comments?since=$since&per_page=100"
$c | Where-Object { $_.user.login -eq $me -and ([datetime]$_.created_at).ToUniversalTime() -ge $S } |
  ForEach-Object { "{0}`t#{1}`t{2}" -f $_.created_at, ($_.issue_url -split '/')[-1], $_.html_url }

"== inline review comments/replies"
$r = J "repos/NVIDIA/cccl/pulls/comments?since=$since&per_page=100"
$r | Where-Object { $_.user.login -eq $me -and ([datetime]$_.created_at).ToUniversalTime() -ge $S } |
  ForEach-Object { "{0}`t#{1}`t{2}" -f $_.created_at, ($_.pull_request_url -split '/')[-1], $_.html_url }

"== commits on my PRs today"
$prs = (gh api -X GET search/issues -f "q=repo:NVIDIA/cccl author:$me is:pr" -f per_page=100 | ConvertFrom-Json).items
foreach ($p in $prs) {
  $cm = gh api "repos/NVIDIA/cccl/pulls/$($p.number)/commits?per_page=100" | ConvertFrom-Json
  $cm | Where-Object { ([datetime]$_.commit.committer.date).ToUniversalTime() -ge $S } |
    ForEach-Object { "#{0}`t{1}`t{2}`t{3}" -f $p.number, $_.commit.committer.date, $_.sha.Substring(0,7), $_.commit.author.name }
}

"== results repo commits today"
$rc = gh api "repos/egeboy35/cublas-fp64-emulation-sm86/commits?since=$since&per_page=100" | ConvertFrom-Json
$rc | ForEach-Object { "{0}`t{1}`t{2}" -f $_.commit.committer.date, $_.sha.Substring(0,7), ($_.commit.message -split "`n")[0] }
