#!/bin/bash
cd /root/lab/cccl-main || exit 1
git ls-tree -r --name-only HEAD | grep -iE 'test.*(fast_mod_div|fpemu/)' | sed -n '1,80p'
git ls-tree -r --name-only HEAD | grep -iE 'test.*fma' | head -20
