#!/bin/bash
cd /root/lab/cccl-main
CONE="cub/cub cudax/include libcudacxx/include libcudacxx/test/support libcudacxx/test/utils libcudacxx/test/libcudacxx/std/numerics/c.math libcudacxx/test/libcudacxx/std/numerics/complex.number"
rm -rf /root/lab/wt-ilogb; git worktree prune
git worktree add -q --no-checkout /root/lab/wt-ilogb fix-ilogb-subnormal
cd /root/lab/wt-ilogb
git sparse-checkout set --cone $CONE
git checkout -q fix-ilogb-subnormal
git log --oneline -1
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr12b_patch.py
F=libcudacxx/include/cuda/std/__cmath/logarithms.h
/root/lab/cf/bin/clang-format -i $F
git diff
export CCCL_ROOT=/root/lab/wt-ilogb
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
T=libcudacxx/test/libcudacxx/std/numerics/c.math/logb_subnormal.pass.cpp
for std in 17 20; do echo "logb_subnormal c++$std: $(bash $S $T il_$std $std | tail -1)"; done
for std in 17 20; do echo "logarithms c++$std: $(bash $S libcudacxx/test/libcudacxx/std/numerics/c.math/logarithms.pass.cpp ilg_$std $std | tail -1)"; done
echo "## path without constexpr bit_cast forced (overlay: _CCCL_HAS_CONSTEXPR_BIT_CAST() -> 0 in logarithms.h)"
O=/root/lab/ovl_ilogb_nobc/cuda/std/__cmath; mkdir -p $O
sed 's/_CCCL_HAS_CONSTEXPR_BIT_CAST()/0/' $F > $O/logarithms.h
echo "logb_subnormal fallback c++17: $(bash $S $T il_fb 17 /root/lab/ovl_ilogb_nobc | tail -1)"
cat > /tmp/il0.cpp <<'EOF'
#include <cuda/std/cmath>
static_assert(cuda::std::ilogb(0.0f) == FP_ILOGB0, "");
static_assert(cuda::std::ilogb(1.0f) == 0, "");
int main() {}
EOF
echo "## g++ constexpr ilogb, fallback forced:"; g++ -std=c++17 -I/root/lab/ovl_ilogb_nobc -I libcudacxx/include -c /tmp/il0.cpp -o /tmp/il0.o && echo ok
