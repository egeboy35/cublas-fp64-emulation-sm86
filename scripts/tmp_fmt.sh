cd /root/lab/wt-sinpi
CF=/root/lab/cf/bin/clang-format
F1=libcudacxx/include/cuda/__fp/fpmp_math_impl_trig.h
F2=libcudacxx/test/libcudacxx/cuda/fp/units/fpmp/math_trigpi_fp64mp2.pass.cpp
$CF -i $F1 $F2
git diff --stat
cp $F2 /mnt/c/Users/egeme/cuda135-lab/repo/src/e30/math_trigpi_fp64mp2.pass.cpp
