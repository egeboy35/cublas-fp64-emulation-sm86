cd /mnt/c/Users/egeme/cuda135-lab/repo
NV=/usr/local/cuda-13.5/bin/nvcc
CC=/root/lab/cccl-main/libcudacxx/include
$NV -O2 -std=c++17 -arch=sm_86 -I$CC src/e34/complex_conform.cu -o /tmp/cc 2>&1 | grep -E "error" -A3 | head -20
echo "== libcu++ complex vs host std"; /tmp/cc 2>&1 | tee results/e34_complex_conform.txt | tail -45
