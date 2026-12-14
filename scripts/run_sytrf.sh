cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
L35=$I/lib:/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib:/usr/local/cuda-13.5/lib64
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -std=c++17 -arch=sm_86 -I$I/include -I/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/include -I/usr/local/cuda-13.3/include src/e31/sytrf_singular.cu -o /tmp/sytrf135 -L$I/lib -lcusolver 2>&1 | grep error -A3 | head
$NV -O2 -std=c++17 -arch=sm_86 -DHAVE_XSYTRF=0 -I/usr/local/cuda-13.3/include src/e31/sytrf_singular.cu -o /tmp/sytrf133 -L/usr/local/cuda-13.3/lib64 -lcusolver 2>&1 | grep error -A3 | head
echo "== CUDA 13.5.1"; LD_LIBRARY_PATH=$L35 /tmp/sytrf135
echo "== CUDA 13.3 (legacy only)"; LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 /tmp/sytrf133
