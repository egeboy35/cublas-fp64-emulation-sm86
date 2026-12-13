#!/bin/bash
# usage: commit_push_test.sh <test path> <commit message file>   (commits on the current branch)
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git add --sparse "$1"
git commit -q -F "$2"
git log --oneline -2
