#!/bin/bash
cd /root/lab/cccl-main
git show --stat --format=%s fix-small-atomic-wrap | head -8
f=$(git show --name-only --format= fix-small-atomic-wrap | grep test | head -1)
echo "$f"
git show fix-small-atomic-wrap:"$f" | head -60
