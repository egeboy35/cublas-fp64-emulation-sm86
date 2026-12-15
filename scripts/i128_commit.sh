#!/bin/bash
set -e
cd /root/lab/wt-i128
G="git -c safe.directory=*"
$G add -u
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -F - <<'EOF'
Disable long double without __int128 when it is wider than double

The x86 80-bit and binary128 long double formats are stored in an
__int128, so with CCCL_DISABLE_INT128_SUPPORT a host-only build hit the
"Unsupported floating point format" static_assert as soon as
<cuda/std/cmath> was included. Treat long double as unsupported in that
case, as CUDA compilation already does. A long double that is binary64
(MSVC, some AArch64 ABIs) does not need __int128 and stays enabled.

Fixes #13260

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
EOF
$G log --oneline -1
