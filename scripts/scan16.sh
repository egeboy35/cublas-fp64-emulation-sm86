#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include
grep -rn "wide_result" . | grep -v "__numeric/clmul.h" | cut -c1-170 | head -8
