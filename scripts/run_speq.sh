cd /mnt/c/Users/egeme/cuda135-lab/repo
mkdir -p src/e34
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e34/sparse_equiv.cu -o /tmp/speq -L/usr/local/cuda-13.3/lib64 -lcusparse 2>&1 | grep -E "error" -A2 | head
echo "== cuSPARSE (installed 13.3 toolkit)"; LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 /tmp/speq 2>&1 | tee results/e34_sparse_equiv.txt
