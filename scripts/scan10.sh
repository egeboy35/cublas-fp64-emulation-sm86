#!/bin/bash
cd /root/lab/cccl-main
git ls-tree -r --name-only HEAD docs/libcudacxx/extended_api/fp | grep -iE "tool|custom|stat" | tr '\n' ' '; echo
F=$(git ls-tree -r --name-only HEAD docs/libcudacxx/extended_api/fp | grep -iE "fptool.rst|fp_custom.rst|custom" | head -1)
echo "== $F"
git show HEAD:$F | grep -vE '^\s*$|^\.\. |^   :' | cut -c1-160 | head -70
git ls-tree -r --name-only HEAD libcudacxx/test/libcudacxx/cuda/fp/units | grep -iE "tool|custom" | sed 's|.*/units/||' | tr '\n' ' '; echo
