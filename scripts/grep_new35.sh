#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
cd $I
echo "== files"
grep -rl -E "bit_compress|bit_expand|bit_repeat|bit_reverse" --include=* . | head -20
grep -rl -E "ceil_ilog10|isclose" . | head -20
grep -rl "LowerBoundSortedValues" . | head
grep -rl "to_chars" . | head -20
echo "== signatures"
grep -rn -E "^\s*\[\[nodiscard\]\].*(bit_compress|bit_expand|bit_repeat|bit_reverse|shl|shr)\b|_CCCL_API.*(bit_compress|bit_expand|bit_repeat|bit_reverse|\bshl\b|\bshr\b)\(" . | head -40
grep -rn -E "(bit_compress|bit_expand|bit_repeat|bit_reverse|shl|shr)\(" cuda/std/__bit/*.h 2>/dev/null | head -40
ls cuda/std/__bit/ 2>/dev/null
ls cuda/__cmath/ 2>/dev/null
