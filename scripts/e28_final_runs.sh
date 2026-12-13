#!/bin/bash
# re-run the e28 host checks on pristine CCCL main (b8e7d1d) so results/*_main.txt reflect unpatched main
export GIT_NO_LAZY_FETCH=1
R=/mnt/c/Users/egeme/cuda135-lab/repo/results
cd /root/lab/cccl-main && git checkout -q main && git log --oneline -1
cd $R
mv -f e28_dist_edges_main.txt e28_dist_edges_with_pr13253.txt
mv -f e28_dist_stats_main.txt e28_dist_stats_main_part2.txt
rm -f e28_philox_discard_dbg_main.txt e28_philox_discard_min_main.txt
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_e28_host.sh
bash $S random_host main > /dev/null 2>&1 &
bash $S dist_edges main > /dev/null 2>&1 &
bash $S philox_issue_repro main > /dev/null 2>&1 &
bash $S canonical_issue_repro main > /dev/null 2>&1 &
wait
grep -c FAIL $R/e28_random_host_main.txt
tail -1 $R/e28_random_host_main.txt
grep -E 'exponential<float>\(1\)' $R/e28_dist_edges_main.txt
cat $R/e28_philox_issue_repro_main.txt $R/e28_canonical_issue_repro_main.txt
