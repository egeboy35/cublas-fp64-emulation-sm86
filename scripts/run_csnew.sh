cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
L35=$I/lib:/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib:/usr/local/cuda-13.5/lib64
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++17 -arch=sm_86 -I$I/include -I/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/include -I/usr/local/cuda-13.3/include src/e31/cusolver_new.cu -o /tmp/csnew -L$I/lib -lcusolver 2>&1 | grep error -A3 | head -30
[ -x /tmp/csnew ] || exit 1
LD_LIBRARY_PATH=$L35 timeout 1500 /tmp/csnew
echo "exit=$?"
