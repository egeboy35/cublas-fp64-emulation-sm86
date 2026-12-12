#!/bin/bash
# verify the issue's reproducer output on main
cat > /tmp/cexp_repro.cu <<'EOF'
#include <cuda/std/complex>
#include <cstdio>

int main()
{
  const double re = -0x1.5f53d6e187416p+9, im = 0x1.9725a715ba868p+9; // about -702.65 + 814.89i
  const auto z = cuda::std::exp(cuda::std::complex<double>(re, im));
  const double e = cuda::std::exp(re);
  std::printf("cuda::std::exp: (%a, %a)\n", z.real(), z.imag());
  std::printf("exp(re)*cis(im): (%a, %a)\n", e * cuda::std::cos(im), e * cuda::std::sin(im));
}
EOF
for t in main 135; do
  I=""; [ $t = main ] && I="-I/root/lab/orig_cexp -I/root/lab/cccl-main/libcudacxx/include"
  /usr/local/cuda-13.5/bin/nvcc -std=c++20 -arch=sm_86 $I -o /tmp/cexp_repro /tmp/cexp_repro.cu 2>&1 | grep -c " error"
  echo "== $t"; /tmp/cexp_repro
done
