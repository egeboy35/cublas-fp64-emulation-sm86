cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
L35=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -std=c++17 -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e32/evdx_range.cu -o /tmp/evdx135 -L$I/lib -lcusolver 2>&1 | grep -E "error" -A3 | head -20
$NV -O2 -std=c++17 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e32/evdx_range.cu -o /tmp/evdx133 -L/usr/local/cuda-13.3/lib64 -lcusolver 2>&1 | grep -E "error" -A3 | head -20
echo "== CUDA 13.5.1"; LD_LIBRARY_PATH=$L35 /tmp/evdx135 > results/e32_evdx_13.5.1.txt 2>&1; tail -3 results/e32_evdx_13.5.1.txt
echo "== CUDA 13.3"; LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 /tmp/evdx133 > results/e32_evdx_13.3.txt 2>&1; tail -3 results/e32_evdx_13.3.txt
