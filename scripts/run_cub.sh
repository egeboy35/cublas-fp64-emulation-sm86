cd /mnt/c/Users/egeme/cuda135-lab/repo
C=/root/lab/cccl-main
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -std=c++17 -arch=sm_86 -I$C/cub -I$C/libcudacxx/include -I$C/thrust src/e35/cub_sweep.cu -o /tmp/cub135 2>&1 | grep -E "error|Error" -A3 | head -40
echo RUN
/tmp/cub135 2>&1 | tee results/e35_cub_sweep.txt
