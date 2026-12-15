set -e
cd /root/lab/cccl-main
if [ ! -d /root/lab/wt-transp ]; then
  git branch -f fix-linalg-transposed-layout FETCH_HEAD
  git worktree add -q --no-checkout /root/lab/wt-transp fix-linalg-transposed-layout
  cd /root/lab/wt-transp
  git sparse-checkout set --cone libcudacxx/include libcudacxx/test/libcudacxx/std/linalg libcudacxx/test/support
  git checkout -q fix-linalg-transposed-layout
fi
cd /root/lab/wt-transp
F=libcudacxx/test/libcudacxx/std/linalg/layouts/transposed_custom_layout.pass.cpp
python3 - "$F" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
old = """  for (int i = 0; i < a.extent(0); ++i)
  {
    for (int j = 0; j < a.extent(1); ++j)"""
new = """  using index_type = typename Extents::index_type;
  for (index_type i = 0; i < a.extent(0); ++i)
  {
    for (index_type j = 0; j < a.extent(1); ++j)"""
assert s.count(old) == 1
open(p, "w").write(s.replace(old, new))
EOF
git diff --stat
NV=/usr/local/cuda-13.5/bin/nvcc
echo "## sign-compare check"
$NV -std=c++17 -arch=sm_86 -x cu -Xcompiler=-Wsign-compare,-Werror -Ilibcudacxx/include -Ilibcudacxx/test/support -include libcudacxx/test/libcudacxx/force_include.h --extended-lambda $F -o /tmp/tcl 2>&1 | grep -E 'error|warning' | head -5 || true
export CCCL_ROOT=/root/lab/wt-transp
for s in 17 20; do bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh $F tcl$s $s; done
