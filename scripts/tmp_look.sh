cd /root/lab/wt-cdiv
F=libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops/complex_divide_range.pass.cpp
wc -l $F
sed -n '1,400p' $F | grep -n 'TEST_\|^template\|^[a-z].*(\|static_assert\|int main\|#if\|#endif\|^}' | head -70
