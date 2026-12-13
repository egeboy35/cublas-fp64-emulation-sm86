#!/bin/bash
# usage: run3.sh <e28 src name>  -> runs on 36, 135, main (main = current branch of cccl-main)
for t in 36 135 main; do
  echo "== $t"
  bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_e28_host.sh $1 $t | tail -n +2
done
