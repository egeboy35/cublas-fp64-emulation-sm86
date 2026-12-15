#!/bin/bash
for i in $(seq 1 21); do grep -q finished /root/lab/run_evdx.log && break; sleep 5; done
cat /root/lab/run_evdx.log
F=/mnt/c/Users/egeme/cuda135-lab/repo/results/e32_evdx_13.5.1.txt
grep -c FAIL $F; grep FAIL $F | awk '{print $2,$3,$5,$6,$7,$8,$9,$10,$11}' | sort | uniq -c | sort -rn | head -15
