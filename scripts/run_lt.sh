cd /mnt/c/Users/egeme/cuda135-lab/repo
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -arch=sm_86 -I$CB/include -I/usr/local/cuda-13.3/include src/e33/lt_epilogue.cu -o /tmp/lt135 -L$CB/lib -lcublasLt -lcublas 2>&1 | grep -E "error" -A2 | head
echo "=== cuBLASLt 13.11 (CUDA 13.5.1)"; LD_LIBRARY_PATH=$CB/lib:/usr/local/cuda-13.5/lib64 /tmp/lt135 2>&1 | tee results/e33_lt_epilogue.txt
