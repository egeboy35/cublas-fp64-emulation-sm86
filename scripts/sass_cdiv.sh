#!/bin/bash
cat > /tmp/kdiv.cu <<'EOF'
#include <cuda/std/complex>
template <class T>
__global__ void kdiv(const cuda::std::complex<T>* a, const cuda::std::complex<T>* b, cuda::std::complex<T>* o)
{
  const int i = threadIdx.x;
  o[i] = a[i] / b[i];
}
template __global__ void kdiv<float>(const cuda::std::complex<float>*, const cuda::std::complex<float>*, cuda::std::complex<float>*);
template __global__ void kdiv<double>(const cuda::std::complex<double>*, const cuda::std::complex<double>*, cuda::std::complex<double>*);
EOF
count() { # $1 overlay-or-empty $2 label
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_86 -cubin ${1:+-I$1} -I/root/lab/wt-cdiv/libcudacxx/include /tmp/kdiv.cu -o /tmp/kdiv.cubin 2>/dev/null
  /usr/local/cuda-13.5/bin/cuobjdump -sass /tmp/kdiv.cubin > /tmp/kdiv.sass
  awk -v L="$2" '/Function :/ {f=$3} /\/\*[0-9a-f]{4}\*\// && !/NOP/ {n[f]++} END {for (k in n) printf "%-10s %-40s %d\n", L, k, n[k]}' /tmp/kdiv.sass | sort
}
mkdir -p /root/lab/ovl_cdiv_main_full/cuda/std/__complex /root/lab/ovl_cdiv_main_full/cuda/std/__cmath
cd /root/lab/wt-cdiv
git show main:libcudacxx/include/cuda/std/__complex/complex.h > /root/lab/ovl_cdiv_main_full/cuda/std/__complex/complex.h
count /root/lab/ovl_cdiv_main_full main
count /root/lab/ovl_cdiv_prev before
count "" now
