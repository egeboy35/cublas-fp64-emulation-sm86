cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
L35=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e33/evec_residual.cu -o /tmp/ev135 -L$I/lib -L$CB/lib -lcusolver -lcublas 2>&1 | grep -E "error" -A2 | head
echo "== CUDA 13.5.1"; LD_LIBRARY_PATH=$L35 /tmp/ev135 2>&1 | tee results/e33_evec_13.5.1.txt | tail -40
