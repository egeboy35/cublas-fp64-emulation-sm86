#!/bin/bash
set -e
cd /root/lab/wt-conj
G="git -c safe.directory=*"
F=libcudacxx/include/cuda/std/__linalg/conj_if_needed.h
python3 - "$F" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
old = "using __adl_conj_t = decltype(conj(::cuda::std::declval<const _Type&>()));\n"
new = "using __adl_conj_t _CCCL_NODEBUG = decltype(conj(::cuda::std::declval<const _Type&>())); // NOLINT(cccl-avoid-adl)\n"
assert s.count(old) == 1
open(p, "w").write(s.replace(old, new))
EOF
/root/lab/cf/bin/clang-format -i "$F"
$G diff
echo "---- changed tests in PR"
$G diff --name-only origin/main...HEAD | grep -E "test/.*\.cpp$" || true
