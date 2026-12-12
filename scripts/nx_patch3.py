import pathlib

t = pathlib.Path("/root/lab/cccl-main/libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp")
s = t.read_text()
old = "1.0L + static_cast<long double>(eps) / 4"
new = "1.0L + static_cast<long double>(static_cast<float>(eps)) / 4"
assert s.count(old) == 1, "test pattern"
t.write_text(s.replace(old, new))
print("patched3b")
