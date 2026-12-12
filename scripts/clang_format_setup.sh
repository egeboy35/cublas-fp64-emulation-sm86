#!/bin/bash
cd /root/lab/cccl-main || exit 1
ls -la .clang-format | head -2
if [ ! -x /root/lab/cf/bin/clang-format ]; then
  python3 -m venv /root/lab/cf >/dev/null 2>&1 || { echo "venv failed"; }
  /root/lab/cf/bin/pip install -q clang-format==22.1.5 2>&1 | tail -2
fi
/root/lab/cf/bin/clang-format --version
for f in "$@"; do
  /root/lab/cf/bin/clang-format --dry-run --Werror "$f" 2>&1 | head -20 && echo "format ok: $f"
done
