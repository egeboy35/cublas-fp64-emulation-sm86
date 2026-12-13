#!/bin/bash
# PR 13248 review round: constexpr coverage + force-tile
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git checkout -q fix-philox-mulhilo || exit 1
git branch --show-current
T=libcudacxx/test/libcudacxx/std/random/engine/philox_word_size.pass.cpp
mkdir -p $(dirname $T)
git show HEAD:$T > $T
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr6b_patch.py || exit 1
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/philox_word_size.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T pws17 17
bash $S $T pws20 20
echo "## original header, c++20 (static_assert should fail)"
bash $S $T pws_orig 20 /root/lab/ovl_philox 2>&1 | head -4
git add --sparse $T
git commit -q -m "Add constant-evaluation checks to philox_word_size.pass.cpp

Check the 100th value of four custom engines and the discard carry case
in a static_assert under C++20, and mark the test unsupported in
force-tile mode like philox.pass.cpp.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01QgkeEovrGKbh19fx8Q65ka"
git log --oneline -2
