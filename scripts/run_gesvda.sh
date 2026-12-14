cd /mnt/c/Users/egeme/cuda135-lab/repo
L33=/usr/local/cuda-13.3/lib64
L35=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive/lib:/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib:/usr/local/cuda-13.5/lib64
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++17 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e31/gesvda_scale.cu -o /tmp/gesvda -L$L33 -lcusolver 2>&1 | grep error -A3 | head
echo "== CUDA 13.3"; LD_LIBRARY_PATH=$L33 /tmp/gesvda
echo "== CUDA 13.5.1"; LD_LIBRARY_PATH=$L35 /tmp/gesvda
