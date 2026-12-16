cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
L35=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e33/gesvdr_scale.cu -o /tmp/gr135 -L$I/lib -lcusolver 2>&1 | grep -E "error" -A2 | head
$NV -O2 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e33/gesvdr_scale.cu -o /tmp/gr133 -L/usr/local/cuda-13.3/lib64 -lcusolver 2>&1 | grep -E "error" -A2 | head
echo "== CUDA 13.5.1"; LD_LIBRARY_PATH=$L35 /tmp/gr135 | tee results/e33_gesvdr_13.5.1.txt
echo "== CUDA 13.3";   LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 /tmp/gr133 | tee results/e33_gesvdr_13.3.txt
