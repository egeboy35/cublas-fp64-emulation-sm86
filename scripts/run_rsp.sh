cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
NV=/usr/local/cuda-13.5/bin/nvcc
$NV -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e33/repro_sp_chol.cu -o /tmp/rsp135 -L$I/lib -L/usr/local/cuda-13.3/lib64 -lcusolver -lcusparse 2>&1 | grep error
$NV -arch=sm_86 -I/usr/local/cuda-13.3/include src/e33/repro_sp_chol.cu -o /tmp/rsp133 -L/usr/local/cuda-13.3/lib64 -lcusolver -lcusparse 2>&1 | grep error
echo "CUDA 13.5.1:"; LD_LIBRARY_PATH=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64:/usr/local/cuda-13.3/lib64 /tmp/rsp135
echo "CUDA 13.3:"; LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 /tmp/rsp133
