cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e33/sp_singular.cu -o /tmp/sp135 -L$I/lib -L/usr/local/cuda-13.3/lib64 -lcusolver -lcusparse 2>&1 | grep -E "error" -A2 | head
$NV -O2 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e33/sp_singular.cu -o /tmp/sp133 -L/usr/local/cuda-13.3/lib64 -lcusolver -lcusparse 2>&1 | grep -E "error" -A2 | head
echo "== 13.5.1"; LD_LIBRARY_PATH=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64:/usr/local/cuda-13.3/lib64 timeout 600 /tmp/sp135 2>&1 | tee results/e33_sp_13.5.1.txt | tail -25
echo "== 13.3"; LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 timeout 600 /tmp/sp133 2>&1 | tee results/e33_sp_13.3.txt | tail -6
