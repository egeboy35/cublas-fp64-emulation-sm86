#!/bin/bash
cd /root/lab/cccl-main || exit 1
git log -1 --format='%H %cd %s'
git rev-parse --is-shallow-repository
git sparse-checkout list 2>&1 | head
git remote -v
git config user.name; git config user.email
which gh || echo "no gh in wsl"
git ls-tree -r --name-only HEAD | grep -iE 'fast_mod_div|fpemu|fp64emu' | head -40
