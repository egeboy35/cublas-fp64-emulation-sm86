foreach ($p in 'libcudacxx/include/cuda/__numeric/add_overflow.h', 'libcudacxx/include/cuda/__numeric/sub_overflow.h', 'libcudacxx/include/cuda/__numeric/div_overflow.h', 'libcudacxx/include/cuda/std/__charconv/from_chars.h', 'libcudacxx/include/cuda/__cmath/ipow.h') {
  "== $p (commits since 2026-06-01)"
  $c = gh api "repos/NVIDIA/cccl/commits?path=$p&since=2026-06-01T00:00:00Z&per_page=20" | ConvertFrom-Json
  foreach ($x in $c) { "$($x.sha.Substring(0,10)) $($x.commit.committer.date) $(($x.commit.message -split "`n")[0])" }
}
"== branch heads"
foreach ($b in 'branch/3.5.x', 'branch/3.6.x') {
  $x = gh api "repos/NVIDIA/cccl/branches/$b" | ConvertFrom-Json
  "$b $($x.commit.sha.Substring(0,10)) $($x.commit.commit.committer.date) $(($x.commit.commit.message -split "`n")[0])"
}
