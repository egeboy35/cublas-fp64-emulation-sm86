"== releases"
gh release list -R NVIDIA/cccl --limit 6
"== release branches"
gh api "repos/NVIDIA/cccl/branches?per_page=100" --paginate --jq '.[].name' | Select-String -Pattern '^branch/3\.[4-9]' | Out-String
"== issue 12322"
gh issue view 12322 -R NVIDIA/cccl --json title,state,closedAt | Out-String
foreach ($q in 'ipow', 'add_overflow', 'sub_overflow', 'div_overflow', 'from_chars', 'overflow_cast', 'mul_overflow') {
  "== PRs: $q"
  gh pr list -R NVIDIA/cccl --state merged --search "$q in:title" --limit 8 --json number,title,mergedAt,labels | ConvertFrom-Json | % { "#$($_.number) $($_.mergedAt) $($_.title) [$(($_.labels | % name) -join ',')]" }
}
