#!/usr/bin/env bash
# Phase 1: switch the CUDA apt repo from the deprecated wsl-ubuntu repo to ubuntu2604, then measure the download.
# Does not install anything except the cuda-keyring package. Never installs a Linux GPU driver in WSL.
set -e
cd /root/lab/dl
URL=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb
curl -fsSLO "$URL"
ls -la cuda-keyring_1.1-1_all.deb
rm -f /etc/apt/sources.list.d/cuda-wsl-ubuntu-x86_64.list
apt-get remove -o DPkg::Lock::Timeout=600 -y --purge cuda-keyring > /dev/null
dpkg -i cuda-keyring_1.1-1_all.deb > /dev/null
ls /etc/apt/sources.list.d/
apt-get update -qq -o Acquire::Retries=3
echo "=== policy ==="
apt-cache policy cuda-toolkit-13-5 | head -6
echo "=== simulated install: package count ==="
apt-get install -s --no-install-recommends cuda-toolkit-13-5 | grep -c '^Inst' || true
echo "=== driver packages in plan (must be none) ==="
apt-get install -s --no-install-recommends cuda-toolkit-13-5 | grep '^Inst' | grep -i -E 'nvidia-driver|cuda-drivers|nvidia-open|libnvidia-compute' || echo none
echo "=== download size ==="
apt-get install --print-uris -qq --no-install-recommends cuda-toolkit-13-5 | awk '{s+=$3} END {printf "%.0f MiB in %d files\n", s/1048576, NR}'
