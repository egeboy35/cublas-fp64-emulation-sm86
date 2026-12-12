#!/bin/bash
set -e
cd /root/lab/cccl-main
git config user.name "Egemen Tuncarslan"
git config user.email "egementuncarslan@hotmail.com"
git remote get-url fork >/dev/null 2>&1 || git remote add fork https://github.com/egeboy35/cccl.git
git config credential.https://github.com.helper '!"/mnt/c/Program Files/GitHub CLI/gh.exe" auth git-credential'
git status --short | head
git branch --show-current
git checkout -q -B fix-fast-mod-div-small-types 4733e10ff67bb1aaeba9d76646ec21b5cf2a9946
git branch --show-current
