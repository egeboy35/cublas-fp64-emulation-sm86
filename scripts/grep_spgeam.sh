#!/bin/bash
H=/usr/local/cuda-13.3/targets/x86_64-linux/include/cusparse.h
grep -n -E 'define CUSPARSE_VER_(MAJOR|MINOR|PATCH|BUILD)' $H
grep -n -A12 'cusparseSpGEAM' $H | grep -v '^--$' | head -90
grep -n -B1 -A4 'CUSPARSE_SPGEAM_ALG' $H | head -12
grep -n -E 'CUSPARSE_SPMV_[A-Z0-9_]+ *=|CUSPARSE_SPMM_[A-Z0-9_]+ *=' $H
