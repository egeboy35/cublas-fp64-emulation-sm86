#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include || exit 1
echo "== mixed-type integer helpers that build on common_type (same pattern as fast_mod_div)"
grep -rln "common_type_t" cuda/__cmath cuda/__numeric 2>/dev/null | sort
echo "== make_unsigned of a common type"
grep -rn "make_unsigned_t<.*[Cc]ommon" cuda/__cmath cuda/__numeric 2>/dev/null | head
echo "== fpemu / fpmp surface"
ls cuda/__fp/ | head -40
grep -c "_CCCL_FPEMU_BUILTIN_DECL" cuda/__fp/*.h 2>/dev/null | grep -v ':0' | head -20
