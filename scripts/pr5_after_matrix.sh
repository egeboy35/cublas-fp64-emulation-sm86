#!/bin/bash
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
R=/mnt/c/Users/egeme/cuda135-lab/repo/results
echo "#### new test against the old small.h"
bash $S/pr5_before.sh
echo "#### repro on CUDA 13.5 headers, cas mode, 10 s timeout"
timeout 10 /root/lab/atom_repro135 cas; echo "exit=$? (124 = killed by timeout)"
echo "#### matrix with the fixed header"
bash $S/atomic_matrix.sh main > $R/e27_atomic_matrix_fixed.txt 2>&1
echo "HANG=$(grep -c HANG $R/e27_atomic_matrix_fixed.txt) WRONG=$(grep -c WRONG $R/e27_atomic_matrix_fixed.txt)"
grep -E 'HANG|WRONG' $R/e27_atomic_matrix_fixed.txt | head -5
