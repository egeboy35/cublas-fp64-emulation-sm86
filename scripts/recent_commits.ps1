$c = @()
foreach ($p in 1, 2, 3) {
  $c += gh api "repos/NVIDIA/cccl/commits?path=libcudacxx/include&since=2026-11-15T00:00:00Z&per_page=100&page=$p" | ConvertFrom-Json
}
$c | % { ($_.commit.message -split "`n")[0] } | ? { $_ -notmatch 'clang-tidy|readability|include-cleaner|Backport|CI|typo|docs|\[docs\]|ifdef|bugprone|cccl-avoid-adl|prologue|misc-|modernize|performance-' } | Select-Object -Unique | Select-Object -First 70
