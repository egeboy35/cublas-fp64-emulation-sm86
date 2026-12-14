cd /mnt/c/Users/egeme/cuda135-lab/repo
for v in main:/root/lab/cccl-main fix:/root/lab/wt-sinpi; do
  n=${v%%:*}; d=${v#*:}
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -I$d/libcudacxx/include src/e30/sinpi_issue_repro.cu -o /tmp/sir_$n && echo "== $n" && /tmp/sir_$n
done
