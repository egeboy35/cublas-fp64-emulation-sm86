foreach ($q in '__float128 host ambiguous', '__float128 device pass', 'float128 sm_86', '__float128 overload host code') {
  "== $q"
  gh search issues --repo NVIDIA/cccl "$q" --limit 6 --json number,title,state | ConvertFrom-Json | % { "#$($_.number) $($_.state) $($_.title)" }
}
"== docs"
