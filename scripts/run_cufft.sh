cd /mnt/c/Users/egeme/cuda135-lab/repo
L33=/usr/local/cuda-13.3/lib64
L35=/root/lab/dl/libcufft-linux-x86_64-12.5.0.65-archive/lib
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++17 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e31/cufft_scan.cu -o /tmp/cufft_scan -L$L33 -lcufft 2>&1 | grep -E 'error' -A3 | head
[ -x /tmp/cufft_scan ] || exit 1
LD_LIBRARY_PATH=$L33 /tmp/cufft_scan 2048 1024 > results/e31_cufft_13.3.txt 2>&1
LD_LIBRARY_PATH=$L35 /tmp/cufft_scan 2048 1024 > results/e31_cufft_13.5.1.txt 2>&1
echo CUFFT_DONE >> results/e31_cufft_13.5.1.txt
