set -e
cd /root/lab/wt-philox
F=libcudacxx/test/libcudacxx/std/random/engine/philox_word_size.pass.cpp
sed -i 's/^constexpr u128 u128_of(/TEST_HOST_DEVICE_FUNC constexpr u128 u128_of(/; s/^constexpr u128 low_bits(/TEST_HOST_DEVICE_FUNC constexpr u128 low_bits(/' $F
git diff --stat
export CCCL_ROOT=/root/lab/wt-philox
for s in 17 20; do bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh $F pws$s $s; done
git add --sparse $F
git -c user.name="Egemen Tuncarslan" -c user.email=egementuncarslan@hotmail.com commit -q -F - <<'EOF'
Mark the 128-bit helpers of philox_word_size.pass.cpp host-device

u128_of and low_bits are called from the host-device test(); nvcc warns
(#20013-D) without --expt-relaxed-constexpr, which -Werror turns into an error.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka
EOF
git log --oneline -1
