foreach ($q in '_CCCL_DISPATCH_NVVM_LATEST_TARGET', 'remainder float128', 'remainder.h sm_100', 'NVVM_LATEST_TARGET') {
  "== $q"
  gh search issues --repo NVIDIA/cccl "$q" --limit 5 --json number,title,state,createdAt | ConvertFrom-Json | % { "#$($_.number) $($_.state) $($_.createdAt) $($_.title)" }
  gh search prs --repo NVIDIA/cccl "$q" --limit 5 --json number,title,state,createdAt | ConvertFrom-Json | % { "PR #$($_.number) $($_.state) $($_.createdAt) $($_.title)" }
}
$p = gh pr view 12875 -R NVIDIA/cccl --json author,mergedAt,statusCheckRollup | ConvertFrom-Json
"#12875 by $($p.author.login) merged $($p.mergedAt); checks: $(($p.statusCheckRollup | group conclusion | % { "$($_.Name)=$($_.Count)" }) -join ' ')"
