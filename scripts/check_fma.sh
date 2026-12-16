#!/bin/bash
cd /root/lab/cccl-main
G="git -c safe.directory=*"
$G fetch -q fork 2>/dev/null
echo "local wt-fma2 HEAD      = $(git -C /root/lab/wt-fma2 -c safe.directory='*' rev-parse --short HEAD)"
echo "fork/fix-fpemu-fma-normalization = $($G rev-parse --short fork/fix-fpemu-fma-normalization 2>&1)"
echo "PR #13220 head (GitHub): $(gh pr view 13220 -R NVIDIA/cccl --json headRefOid --jq .headRefOid 2>/dev/null | cut -c1-9)"
