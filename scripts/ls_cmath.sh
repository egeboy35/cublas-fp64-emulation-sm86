#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda
ls __cmath/ 2>/dev/null
echo ---
ls __numeric/ 2>/dev/null
echo ---
ls ../cuda/std/__charconv 2>/dev/null
echo ---
ls std/__charconv 2>/dev/null
echo --- tests
ls /root/lab/cccl-main/libcudacxx/test/libcudacxx/cuda/cmath 2>/dev/null | head -50
