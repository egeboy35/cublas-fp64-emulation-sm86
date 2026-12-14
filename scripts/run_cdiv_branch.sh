cd /mnt/c/Users/egeme/cuda135-lab/repo
python3 scripts/patch_cdiv_branch.py
NV=/usr/local/cuda-13.5/bin/nvcc
I=/root/lab/wt-cdiv/libcudacxx/include
$NV -O3 -std=c++17 -arch=sm_86 -I/root/lab/ovl_cdiv_4dc -I$I src/e31/cdiv_dep_bench.cu -o /tmp/bench_old
$NV -O3 -std=c++17 -arch=sm_86 -I$I src/e31/cdiv_dep_bench.cu -o /tmp/bench_new
for r in 1 2 3 4; do echo -n "4dc159e: "; /tmp/bench_old | tail -1; echo -n "branch:  "; /tmp/bench_new | tail -1; done
C=/usr/local/cuda-13.5/bin/cuobjdump
for b in old new; do echo -n "$b SASS lines: "; $C -sass /tmp/bench_$b | grep -cE '^\s+/\*[0-9a-f]{4}\*/'; done
