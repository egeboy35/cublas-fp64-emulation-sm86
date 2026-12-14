cd /mnt/c/Users/egeme/cuda135-lab/repo
P=${1:-cusolver_scale}
L33=/usr/local/cuda-13.3/lib64
L35=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive/lib:/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib:/usr/local/cuda-13.5/lib64
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++17 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e31/$P.cu -o /tmp/$P -L$L33 -lcusolver -lcublas 2>&1 | grep -E 'error' -A3 | head -30
[ -x /tmp/$P ] || exit 1
echo "== cuSOLVER from CUDA 13.3"; LD_LIBRARY_PATH=$L33 timeout 900 /tmp/$P
echo "== cuSOLVER from CUDA 13.5.1"; LD_LIBRARY_PATH=$L35 timeout 900 /tmp/$P
