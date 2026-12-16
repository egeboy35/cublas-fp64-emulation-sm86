cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
L35=$CB/lib:/usr/local/cuda-13.5/lib64
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -arch=sm_86 -I$CB/include -I/usr/local/cuda-13.3/include src/e33/emu_shapes.cu -o /tmp/emu135 -L$CB/lib -lcublas 2>&1 | grep -E "error" -A2 | head
echo "== cuBLAS 13.11 (CUDA 13.5.1)"; LD_LIBRARY_PATH=$L35 /tmp/emu135 2>&1 | tee results/e33_emu_shapes.txt | tail -50
