#!/bin/bash
set -e
cd /root/lab/wt-conj
G="git -c safe.directory=*"
$G add libcudacxx/include/cuda/std/__linalg/conj_if_needed.h
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -F - <<'EOF'
Mark the ADL conj alias for clang-tidy

The alias that probes for an ADL conj is deliberately unqualified, so
suppress cccl-avoid-adl on that line, and mark it _CCCL_NODEBUG as the
other internal aliases in __linalg are.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
EOF
$G log --oneline -2
