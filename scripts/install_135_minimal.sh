#!/usr/bin/env bash
# Install the minimal CUDA 13.5 component set next to CUDA 13.3 (no driver packages).
set -e
PKGS="$(cat /root/lab/dl/minimal_set.txt) cccl-13-5"
DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends -o DPkg::Lock::Timeout=600 $PKGS 2>&1 | grep -E '^(Get|Setting up|E:)' | tail -n 40
echo "=== installed ==="
ls -d /usr/local/cuda-13.*
readlink -f /usr/local/cuda
/usr/local/cuda-13.5/bin/nvcc --version | tail -2
ls /usr/local/cuda-13.5/bin | tr '\n' ' '; echo
f=$(find /usr/local/cuda-13.5/targets/x86_64-linux/include/cccl -name version.h -path '*__cccl*' | head -1); grep -h 'define CCCL_VERSION ' "$f"
grep -rln 'sin2pif' /usr/local/cuda-13.5/targets/x86_64-linux/include | head -3
grep -rl 'DeviceBatchedTopK' /usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cub | head -2
