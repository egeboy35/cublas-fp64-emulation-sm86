import re
import sys

root = sys.argv[1]
H = root + "/libcudacxx/include/cuda/std/__limits/numeric_limits_ext.h"
T = root + "/libcudacxx/test/libcudacxx/std/language.support/support.limits/limits/numeric.limits.members/"

# type -> {member: (old, new)}
fix = {
    "__nv_fp8_e4m3": {"min_exponent": (-6, -5), "min_exponent10": (-2, -1), "max_exponent": (8, 9)},
    "__nv_fp8_e5m2": {"min_exponent": (-15, -13), "min_exponent10": (-5, -4), "max_exponent": (15, 16)},
    "__nv_fp8_e8m0": {"min_exponent": (-127, -126), "min_exponent10": (-39, -38), "max_exponent": (127, 128)},
    "__nv_fp6_e2m3": {"min_exponent": (0, 1), "max_exponent": (2, 3)},
    "__nv_fp6_e3m2": {"min_exponent": (-2, -1), "min_exponent10": (-1, 0), "max_exponent": (4, 5)},
    "__nv_fp4_e2m1": {"min_exponent": (0, 1), "max_exponent": (2, 3)},
}

s = open(H).read()
for ty, members in fix.items():
    start = s.index("class __numeric_limits_impl<" + ty + ",")
    end = s.index("};", start)
    block = s[start:end]
    for m, (old, new) in members.items():
        pat = re.compile(r"(static constexpr int " + m + r"\s*= )" + re.escape(str(old)) + ";")
        block, n = pat.subn(lambda mo: mo.group(1) + str(new) + ";", block)
        assert n == 1, (ty, m)
    s = s[:start] + block + s[end:]
open(H, "w").write(s)

for m in ("min_exponent", "max_exponent", "min_exponent10"):
    p = T + m + ".pass.cpp"
    t = open(p).read()
    for ty, members in fix.items():
        if m not in members:
            continue
        old, new = members[m]
        a = "test<" + ty + ", " + str(old) + ">();"
        assert t.count(a) == 1, (p, a)
        t = t.replace(a, "test<" + ty + ", " + str(new) + ">();")
    open(p, "w").write(t)
print("patched")
