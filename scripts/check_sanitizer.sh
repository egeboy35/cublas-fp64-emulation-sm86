#!/bin/bash
# Which compute-sanitizer builds accept this GPU under WSL2?
cd /tmp
cat > /tmp/cs_min.cu <<'EOF'
#include <cstdio>
__global__ void k(int* p) { p[threadIdx.x] = threadIdx.x; }
int main() { int* p; cudaMalloc(&p, 32 * 4); k<<<1, 33>>>(p); cudaError_t e = cudaDeviceSynchronize(); printf("kernel: %s\n", cudaGetErrorString(e)); return 0; }
EOF
/usr/local/cuda-13.5/bin/nvcc -arch=sm_86 -o /tmp/cs_min /tmp/cs_min.cu
for v in 13.3 13.5; do
  CS=/usr/local/cuda-$v/bin/compute-sanitizer
  if [ -x $CS ]; then
    echo "== compute-sanitizer from CUDA $v: $($CS --version | grep -i version | head -1)"
    $CS --tool memcheck /tmp/cs_min 2>&1 | head -6
  else
    echo "== CUDA $v: no compute-sanitizer at $CS"; ls /usr/local/cuda-$v/ 2>/dev/null | head -20
  fi
done
ls -d /usr/local/cuda-*/compute-sanitizer /usr/local/cuda-*/bin/compute-sanitizer 2>/dev/null
dpkg -l | grep -i sanitizer | awk '{print $2, $3}'
