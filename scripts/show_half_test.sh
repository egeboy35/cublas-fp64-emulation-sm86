#!/bin/bash
cd /root/lab/cccl-main
f=$(git show --name-only --format= fix-nvfp16-nextafter | grep test | head -1)
echo "$f"
git show fix-nvfp16-nextafter:"$f" | grep -n -E 'include|HAS_NV|__half' | head -20
