cd /mnt/c/Users/egeme/cuda135-lab/repo
NV=/usr/local/cuda-13.5/bin/nvcc
for v in main:/root/lab/cccl-main fix:/root/lab/wt-sinpi; do
  name=${v%%:*}; dir=${v#*:}
  $NV -std=c++17 -O3 -arch=sm_86 -I$dir/libcudacxx/include src/e30/sinpi_bench.cu -o /tmp/bench_$name 2>&1 | grep -m3 error
done
for r in 1 2; do for name in main fix; do echo -n "$name: "; /tmp/bench_$name; done; done | tee results/e30_fpmp_sinpi_bench.txt
