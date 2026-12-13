#!/bin/bash
# usage: pr_status.sh (run on Windows side through wsl? gh is on Windows) - kept for reference
for n in 13248 13250 13253 13257 13259 13263 13265 13267 13269; do
  echo "$n $(gh pr view $n --repo NVIDIA/cccl --json state,reviews,comments --jq '"\(.state) reviews=\(.reviews|length) comments=\(.comments|length) last=\((.comments|last|.author.login) // "-")"')"
done
