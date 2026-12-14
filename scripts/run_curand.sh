cd /mnt/c/Users/egeme/cuda135-lab/repo
L33=/usr/local/cuda-13.3/lib64
L35=/root/lab/dl/libcurand-linux-x86_64-10.4.5.76-archive/lib
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++17 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e31/curand_sweep.cu -o /tmp/crs -L$L33 -lcurand || exit 1
LD_LIBRARY_PATH=$L33 /tmp/crs > results/e31_curand_13.3.txt
LD_LIBRARY_PATH=$L35 /tmp/crs > results/e31_curand_13.5.1.txt
head -1 results/e31_curand_13.3.txt; head -1 results/e31_curand_13.5.1.txt
echo "== lines that differ (13.3 < > 13.5.1)"
diff <(tail -n +2 results/e31_curand_13.3.txt) <(tail -n +2 results/e31_curand_13.5.1.txt) | head -40
echo "== range violations or nonfinite in 13.5.1"
grep -v 'out_of_range=0 nonfinite=0' results/e31_curand_13.5.1.txt | grep 'hash=' | head -20
grep -c 'offset_matches=0' results/e31_curand_13.5.1.txt
grep 'odd normal' results/e31_curand_13.5.1.txt
