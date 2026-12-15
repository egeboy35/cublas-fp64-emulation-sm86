p = "/root/lab/wt-i128/libcudacxx/include/cuda/std/__cccl/dialect.h"
s = open(p).read()
old = """// Fixme: replace the condition with (!_CCCL_DEVICE_COMPILATION())
// FIXME: Enable this for clang-cuda in a followup
#if !_CCCL_CUDA_COMPILATION() && !defined(CCCL_DISABLE_LONG_DOUBLE_SUPPORT)
"""
new = """// Fixme: replace the condition with (!_CCCL_DEVICE_COMPILATION())
// FIXME: Enable this for clang-cuda in a followup
// A long double wider than double (x86 80-bit or binary128) is stored in an __int128, so it needs __int128 support.
#if !_CCCL_CUDA_COMPILATION() && !defined(CCCL_DISABLE_LONG_DOUBLE_SUPPORT) \\
  && (_CCCL_HAS_INT128() || !defined(__LDBL_MANT_DIG__) || __LDBL_MANT_DIG__ == 53)
"""
assert s.count(old) == 1
open(p, "w").write(s.replace(old, new))
print("patched")
