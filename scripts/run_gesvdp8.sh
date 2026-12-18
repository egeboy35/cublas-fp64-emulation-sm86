cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -O2 -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e35/repro_gesvdp8.cu -o /tmp/g8_135 -L$I/lib -L$CB/lib -lcusolver -lcublas 2>&1 | head
$NV -O2 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e35/repro_gesvdp8.cu -o /tmp/g8_133 -L/usr/local/cuda-13.3/lib64 -lcusolver -lcublas 2>&1 | head
echo "=== 13.5.1"; LD_LIBRARY_PATH=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64 /tmp/g8_135 | tee results/e35_repro_gesvdp8_135.txt
echo "=== 13.3";   LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64:/usr/local/cuda-13.5/lib64 /tmp/g8_133 | tee results/e35_repro_gesvdp8_133.txt
