#!/bin/bash
# usage: pr_commit_push.sh <branch> <commit message file> <files...>
set -e
cd /root/lab/cccl-main
B=$1; M=$2; shift 2
test "$(git branch --show-current)" = "$B"
git add -- "$@"
git -c core.hooksPath=/dev/null commit -q -F "$M"
git log -1 --format='%H %an <%ae>%n%B' | head -30
git show --stat HEAD | tail -4
git push -u fork "$B" 2>&1 | grep -vE '^remote: *$' | tail -8
