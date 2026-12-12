#!/bin/bash
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
cd /root/lab/cccl-main || exit 1
CU=/usr/local/cuda-13.5/targets/x86_64-linux/include
T=libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp
H=libcudacxx/include/cuda/std/__cmath/rounding_functions.h
python3 $S/nx_patch3.py || exit 1
/root/lab/cf/bin/clang-format -i $T
/root/lab/cf/bin/clang-format --dry-run --Werror $T && echo clang-format clean
git diff --check && echo diff-check clean
# a variant that converts the destination to T first must fail the new assertion
O=/root/lab/ovl_c
mkdir -p $O/cuda/std/__cmath && cp $H $O/cuda/std/__cmath/rounding_functions.h
python3 - "$O/cuda/std/__cmath/rounding_functions.h" <<'EOF'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
old = "  const long double __x_ld = ::cuda::std::__nvfp16_to_float(__x);"
new = "  const long double __x_ld = ::cuda::std::__nvfp16_to_float(__x);\n  __y = ::cuda::std::__nvfp16_to_float(::cuda::std::__nvfp16_from_float<_Tp>(static_cast<float>(__y)));"
assert s.count(old) == 1; p.write_text(s.replace(old, new))
EOF
for v in early fixed; do
  OV=""; [ $v = early ] && OV=-I$O
  echo "== g++ c++17, nexttoward that converts y to T first: $v"
  g++ -std=c++17 $OV -Ilibcudacxx/include -Ilibcudacxx/test/support -I$CU -x c++ $T -o /root/lab/rnd_$v 2>&1 | grep error | head -3
  /root/lab/rnd_$v; echo "exit=$?"
done
rm -rf $O /root/lab/rnd_early /root/lab/rnd_fixed
g++ -std=c++20 -Ilibcudacxx/include -Ilibcudacxx/test/support -I$CU -x c++ $T -o /root/lab/rnd20 && /root/lab/rnd20; echo "g++ c++20 exit=$?"; rm -f /root/lab/rnd20
bash $S/cccl_test.sh $T rnd_c 17
git diff --stat
