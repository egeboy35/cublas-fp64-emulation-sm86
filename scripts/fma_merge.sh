#!/bin/bash
set -e
cd /root/lab/cccl-main
G="git -c safe.directory=*"
B=fix-fpemu-fma-normalization
REB=ba205e6a9
$G fetch -q --shallow-since=2026-12-01 origin main
$G fetch -q fork $B
echo "fork head: $($G rev-parse --short fork/$B)"
echo "merge-base: $($G merge-base origin/main fork/$B | cut -c1-9)"
if [ ! -d /root/lab/wt-fma2 ]; then $G worktree add -q -b $B-merge /root/lab/wt-fma2 fork/$B; fi
cd /root/lab/wt-fma2
ID=(-c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com")
$G "${ID[@]}" merge --no-ff --no-commit origin/main >/tmp/merge.out 2>&1 || true
tail -3 /tmp/merge.out
$G status --short | grep -E "^(UU|AA|DU|UD)" || echo "no unmerged paths"
$G checkout $REB~1 -- libcudacxx/include/cuda/__fp/fpemu_impl_fma.h libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
$G add libcudacxx/include/cuda/__fp/fpemu_impl_fma.h libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
$G "${ID[@]}" commit -q -F - <<'EOF'
Merge main into fix-fpemu-fma-normalization

Resolve the conflict with #13216, which moved the fma normalization to
__fpemu_hi64 / __fpemu_lo64: the fix is now countl_zero(__lo) + 63.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
EOF
$G checkout $REB -- libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
$G add libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
$G "${ID[@]}" commit -q -C $REB
echo "== tree vs rebased version (must be empty):"
$G diff --stat $REB HEAD
echo "== diff vs main:"
$G diff --stat origin/main HEAD
$G log --oneline -4
echo "fast-forward check: $($G merge-base --is-ancestor fork/$B HEAD && echo yes)"
