#!/bin/bash
for V in 13.5 13.3; do
  echo "== $V headers"; ls /usr/local/cuda-$V/targets/x86_64-linux/include | grep -v -E '^(cccl|crt|nv|cooperative_groups)$' | tr '\n' ' '; echo
  echo "== $V libs"; ls /usr/local/cuda-$V/targets/x86_64-linux/lib | grep -E '\.so$' | tr '\n' ' '; echo
done
dpkg -l | grep -i -E 'cusparse|cufft|curand|cusolver|npp|nvjpeg' | awk '{print $2, $3}' | head -20
ls /root/lab/dl 2>/dev/null
df -h / | tail -1
