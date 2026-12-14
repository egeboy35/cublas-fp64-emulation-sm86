cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
L35=$I/lib:/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib:/usr/local/cuda-13.5/lib64
for p in repro_sytrf repro_gesvda; do
  /usr/local/cuda-13.5/bin/nvcc -arch=sm_86 -I/usr/local/cuda-13.3/include src/e31/$p.cu -o /tmp/$p -L/usr/local/cuda-13.3/lib64 -lcusolver 2>&1 | grep error
  echo "== $p, cuSOLVER from CUDA 13.5.1"; LD_LIBRARY_PATH=$L35 /tmp/$p
  echo "== $p, cuSOLVER from CUDA 13.3"; LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 /tmp/$p
done
