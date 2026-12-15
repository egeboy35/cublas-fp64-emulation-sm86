#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo/results
for f in e32_evdx_13.5.1.txt e32_evdx_13.3.txt; do
  echo "== $f"
  grep FAIL $f | cut -c1-150
done
