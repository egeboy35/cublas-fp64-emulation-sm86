cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -O2 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e31/curand_odd.cu -o /tmp/codd -L/usr/local/cuda-13.3/lib64 -lcurand || exit 1
for L in /usr/local/cuda-13.3/lib64 /root/lab/dl/libcurand-linux-x86_64-10.4.5.76-archive/lib; do echo "== $L"; LD_LIBRARY_PATH=$L /tmp/codd; done 2>&1 | tee results/e31_curand_odd.txt
