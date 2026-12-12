#!/bin/bash
# new function-like identifiers in CUDA 13.5 headers (outside CCCL) compared with 13.3
A=/usr/local/cuda-13.3/targets/x86_64-linux/include
B=/usr/local/cuda-13.5/targets/x86_64-linux/include
ids() { (cd $1; find . -path ./cccl -prune -o -type f \( -name '*.h' -o -name '*.hpp' \) -print | sort | while read f; do
  [ -f "$2/$f" ] || continue   # only headers present in both trees
  grep -o -E '\b(__[a-z][A-Za-z0-9_]*|cuda[A-Z][A-Za-z0-9_]*|cu[A-Z][A-Za-z0-9_]*)\s*\(' "$f" | sed 's/\s*($//' | sed "s|^|$f |"
done) | sort -u; }
ids $A $B > /tmp/ids133.txt
ids $B $A > /tmp/ids135.txt
comm -13 /tmp/ids133.txt /tmp/ids135.txt | grep -v -E '__internal|__nv_cvt_.*ue5m3|_TL|__CUDA_|___' | awk '{print $1": "$2}' | head -150
