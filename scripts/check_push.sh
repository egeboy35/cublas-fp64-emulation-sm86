#!/bin/bash
echo "=== results repo"
git -C /mnt/c/Users/egeme/cuda135-lab/repo status -sb | head -1
git -C /mnt/c/Users/egeme/cuda135-lab/repo log --oneline -1
echo
echo "=== CCCL branches (local HEAD vs fork remote)"
cd /root/lab/cccl-main
G="git -c safe.directory=*"
$G fetch -q fork 2>/dev/null
for wt in wt-conj wt-fma2 wt-lim wt-i128; do
  d=/root/lab/$wt
  [ -d "$d" ] || { echo "$wt: (yok)"; continue; }
  b=$(git -C "$d" -c safe.directory='*' rev-parse --abbrev-ref HEAD)
  lh=$(git -C "$d" -c safe.directory='*' rev-parse --short HEAD)
  rh=$(git -C "$d" -c safe.directory='*' rev-parse --short fork/$b 2>/dev/null)
  if [ "$lh" = "$rh" ]; then st="PUSH TAMAM"; else st="FARKLI (local $lh, fork $rh)"; fi
  echo "$b : $st"
done
