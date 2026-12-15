#!/bin/bash
set -e
cd /root/lab/wt-conj
G="git -c safe.directory=*"
$G add libcudacxx/include/cuda/std/__linalg/conj_if_needed.h libcudacxx/include/cuda/std/__linalg/conjugated.h
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -F - <<'EOF'
Rename _HasADLConj to __has_adl_conj

Apply the review suggestion, and update the use in conjugated.h too.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
EOF
$G log --oneline -1
