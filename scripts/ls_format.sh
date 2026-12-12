#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
ls $I/cuda/std/ | tr '\n' ' '; echo
echo "== __charconv"; ls $I/cuda/std/__charconv/
echo "== __format"; ls $I/cuda/std/__format/ 2>/dev/null | tr '\n' ' '; echo
echo "== format header"; head -60 $I/cuda/std/format 2>/dev/null | grep -E 'include|if|error|define' | head -30
echo "== charconv header"; grep -E 'include' $I/cuda/std/charconv
echo "== to_chars signatures"; grep -n -E '_CCCL_API.*to_chars|^to_chars|__to_chars' $I/cuda/std/__charconv/to_chars.h | head -20
grep -rn "from_chars" $I/cuda/std/ | head -5
