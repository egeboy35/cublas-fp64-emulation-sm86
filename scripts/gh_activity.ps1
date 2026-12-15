$items = gh search issues --repo NVIDIA/cccl --author egeboy35 --limit 40 --sort updated --json number,title,state,isPullRequest,updatedAt,commentsCount | ConvertFrom-Json
foreach ($i in $items) {
  $kind = if ($i.isPullRequest) { "PR" } else { "IS" }
  "{0} {1} {2} c={3} {4} {5}" -f $i.number, $i.state, $kind, $i.commentsCount, $i.updatedAt, $i.title.Substring(0, [Math]::Min(90, $i.title.Length))
}
"=== notifications"
gh api notifications --jq '.[] | select(.repository.full_name == "NVIDIA/cccl") | .updated_at + " " + .reason + " " + .subject.type + " " + .subject.title' | Select-Object -First 30
