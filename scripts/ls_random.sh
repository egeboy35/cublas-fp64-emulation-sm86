#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
echo "== random"; ls $I/cuda/std/__random/ | tr '\n' ' '; echo
ls $I/cuda/std/__random/*/ 2>/dev/null | tr '\n' ' '; echo
echo "== linalg"; ls $I/cuda/std/__linalg/ | tr '\n' ' '; echo
echo "== cuda/ top"; ls $I/cuda/ | tr '\n' ' '; echo
echo "== from_chars"; grep -n -E '_CCCL_API.*from_chars|^from_chars|chars_format' $I/cuda/std/__charconv/from_chars.h | head
grep -n -E 'to_chars\(' $I/cuda/std/__charconv/to_chars.h | head
