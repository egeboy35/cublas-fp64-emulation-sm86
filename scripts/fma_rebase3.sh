#!/bin/bash
set -e
R=/mnt/c/Users/egeme/cuda135-lab/repo
cd /root/lab/wt-fma
G="git -c safe.directory=*"
ID="-c user.name=Egemen_Tuncarslan -c user.email=egementuncarslan@hotmail.com"
T=libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
C1=$($G rev-parse HEAD~1); C2=$($G rev-parse HEAD)
$G log -1 --format=%B $C1 | sed 's/countl_zero(__m\[0\] + 64)/countl_zero(__lo + 64)/; s/countl_zero(__m\[0\]) + 63/countl_zero(__lo) + 63/' > /tmp/msg1
grep -n "__m\[" /tmp/msg1 || echo "msg1 clean"
$G reset -q --hard $C1
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q --amend -F /tmp/msg1
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" cherry-pick $C2 >/dev/null
cp /tmp/fma_new.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
$G add $T
$G -c user.name="Egemen Tuncarslan" -c user.email="egementuncarslan@hotmail.com" commit -q -F - <<'EOF'
Check fp64emu_unpacked in the fma product-error test

The packed and the unpacked types share the fma core, and
fp64emu_unpacked had the same normalization bug. Run the same exact
and exact-cancellation checks for it with fma and __fma_rn.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
EOF
$G log --format='%h %an | %s' -4
export CCCL_ROOT=/root/lab/wt-fma
D=libcudacxx/test/libcudacxx/cuda/fp/units/fpemu
for s in 17 20; do bash $R/scripts/cccl_test.sh $T fpe_$s $s 2>&1 | tail -2; done
for t in core core_unpacked api api_unpacked; do bash $R/scripts/cccl_test.sh $D/$t.pass.cpp fpe_${t} 20 2>&1 | tail -2; done
