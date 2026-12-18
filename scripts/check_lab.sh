H=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive/include/cusolverDn.h
echo "=== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -1
echo "=== nvcc"; /usr/local/cuda-13.5/bin/nvcc --version 2>&1 | tail -1
echo "=== dirs"
ls -d /usr/local/cuda-13.3 /usr/local/cuda-13.5 2>&1
ls -d /root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive 2>&1
ls /mnt/c/Users/egeme/cuda135-lab/repo/README.md 2>&1
echo "=== untested-routine API presence (count of decls)"
for sym in cusolverDnXgesvdp cusolverDnXgesvd cusolverDnXsyevdx cusolverDnXtrtri cusolverDnXlarft; do
  printf "%s " "$sym"; grep -c "$sym" "$H" 2>/dev/null || echo 0
done
