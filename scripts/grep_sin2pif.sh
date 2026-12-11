#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include
grep -rln "__sin2pif" $I 2>/dev/null | head
for f in $(grep -rln "__sin2pif" $I 2>/dev/null | head -4); do
  echo "=== $f"
  grep -n -B40 -A6 "__sin2pif *(" $f | grep -v "^--$" | head -120
done
