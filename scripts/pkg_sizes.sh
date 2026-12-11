#!/bin/bash
# Download sizes of the remaining CUDA 13.5 packages (no download).
for p in libcusparse-13-5 libcusparse-dev-13-5 cuda-nsight-compute-13-5 nsight-compute-2026.4.0; do
  s=$(apt-cache show $p 2>/dev/null | grep -m1 "^Size:" | awk '{printf "%.0f MiB", $2/1048576}')
  i=$(apt-cache show $p 2>/dev/null | grep -m1 "^Installed-Size:" | awk '{printf "%.0f MiB", $2/1024}')
  echo "$p | download ${s:-n/a} | installed ${i:-n/a}"
done
apt-cache depends cuda-nsight-compute-13-5 2>/dev/null | head -5
apt-cache search nsight-compute 2>/dev/null | head -5
