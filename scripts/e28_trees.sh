#!/bin/bash
# run random_host on 3.6 and 13.5 trees, print failures
cd /root/lab
R=/mnt/c/Users/egeme/cuda135-lab/repo/results
for t in 36 135; do
  rm -f /root/lab/build/e28/random_host_$t
  bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_e28_host.sh random_host $t > /tmp/e28t_$t.log 2>&1
  echo "== $t"; head -3 /tmp/e28t_$t.log | cut -c1-200
  grep -E 'FAIL|failures|killed' $R/e28_random_host_$t.txt | cut -c1-150
done
