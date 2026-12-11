#!/usr/bin/env bash
# List CUDA 13.5 component packages with their download sizes, then size a minimal set.
apt-cache search --names-only '^cuda-.*-13-5$' | awk '{print $1}' | sort > /root/lab/dl/pkgs135.txt
echo "=== all 13-5 packages with size (MiB) ==="
while read p; do s=$(apt-cache show "$p" 2>/dev/null | awk '/^Size:/{print $2; exit}'); printf "%-40s %6.1f\n" "$p" "$(echo "${s:-0}/1048576" | bc -l)"; done < /root/lab/dl/pkgs135.txt
MIN="cuda-nvcc-13-5 cuda-cudart-dev-13-5 cuda-cccl-13-5 cuda-crt-13-5 cuda-nvvm-13-5 cuda-tileiras-13-5 cuda-sanitizer-13-5 cuda-cuobjdump-13-5 cuda-nvdisasm-13-5 cuda-nvprune-13-5 cuda-nvrtc-dev-13-5 cuda-driver-dev-13-5 cuda-culibos-dev-13-5"
AVAIL=""
for p in $MIN; do grep -qx "$p" /root/lab/dl/pkgs135.txt && AVAIL="$AVAIL $p" || echo "not found: $p"; done
echo "=== minimal set:$AVAIL ==="
apt-get install --print-uris -qq --no-install-recommends $AVAIL | awk '{s+=$3; n++} END {printf "%.0f MiB in %d files\n", s/1048576, n}'
apt-get install -s --no-install-recommends $AVAIL | grep '^Inst' | awk '{print $2}' | tr '\n' ' '
echo
echo "$AVAIL" > /root/lab/dl/minimal_set.txt
