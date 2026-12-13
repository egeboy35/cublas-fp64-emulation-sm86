#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/std/__charconv
wc -l *.h
grep -nE 'API|^template|_CCCL_TEMPLATE|_CCCL_REQUIRES' to_chars.h from_chars.h | cut -c1-200
ls /root/lab/cccl-main/libcudacxx/test/libcudacxx/std/utilities/charconv/ 2>/dev/null
ls /root/lab/cccl-main/libcudacxx/test/libcudacxx/std/utilities/charconv/* 2>/dev/null | head -30
