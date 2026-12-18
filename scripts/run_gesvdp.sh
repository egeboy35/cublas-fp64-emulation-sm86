cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
NV=/usr/local/cuda-13.5/bin/nvcc
echo "### build 13.5.1 (archive)"
$NV -O2 -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e34/gesvdp_scale.cu -o /tmp/gesvdp135 -L$I/lib -L$CB/lib -lcusolver -lcublas 2>&1 | grep -E "error" -A2 | head
echo "### build 13.3 (installed)"
$NV -O2 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e34/gesvdp_scale.cu -o /tmp/gesvdp133 -L/usr/local/cuda-13.3/lib64 -lcusolver -lcublas 2>&1 | grep -E "error" -A2 | head
echo "=== CUDA 13.5.1"
LD_LIBRARY_PATH=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64 /tmp/gesvdp135 2>&1 | tee results/e34_gesvdp_scale_135.txt
echo "=== CUDA 13.3"
LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64:/usr/local/cuda-13.5/lib64 /tmp/gesvdp133 2>&1 | tee results/e34_gesvdp_scale_133.txt
