R=/mnt/c/Users/egeme/cuda135-lab/repo
cd /root/lab/wt-cdiv
python3 $R/scripts/patch_cdiv_test.py
T=libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops
/root/lab/cf/bin/clang-format -i $T/complex_divide_range.pass.cpp libcudacxx/include/cuda/std/__complex/complex.h
git diff --stat
export CCCL_ROOT=/root/lab/wt-cdiv
for t in complex_divide_range complex_divide_complex scalar_divide_complex complex_divide_scalar; do
  for s in 17 20; do bash $R/scripts/cccl_test.sh $T/$t.pass.cpp ${t}_$s $s; done
done
echo "## new test against the PR head without the branch"
mkdir -p /root/lab/ovl_cdiv_4dc/cuda/std/__complex
bash $R/scripts/cccl_test.sh $T/complex_divide_range.pass.cpp cdr_old 20 /root/lab/ovl_cdiv_4dc
