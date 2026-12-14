#!/bin/bash
for r in 1 2 3; do for t in main before now; do echo "[$t] $(/tmp/cb_$t | tr '\n' ' ')"; done; done | tee -a /mnt/c/Users/egeme/cuda135-lab/repo/results/e29_cdiv_bench.txt
