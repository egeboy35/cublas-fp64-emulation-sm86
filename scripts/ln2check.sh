#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include
grep -n 'ln2\|_LIBCUDACXX_NUMBERS\|define' cuda/std/numbers | head -20
python3 - <<'EOF'
from decimal import Decimal as D, getcontext
getcontext().prec = 60
l = D('0.693147180559945309417232121458176568075500134360255254120680')
d = D(0.6931471805599453)
u = D(0.6931471805599454)
print("double(ln2)      =", d)
print("ln2 - double(ln2) =", l - d, "(the tail for a correctly rounded ln2)")
print("ln2 - next double =", l - u, "(the constant in the code assumes this)")
import struct
print(hex(struct.unpack('<Q', struct.pack('<d', 0.6931471805599453))[0]))
print(repr(float(l - d)))
EOF
