cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
/usr/local/cuda-13.5/bin/nvcc -O2 -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e32/repro_evdx_form.cu -o /tmp/revf -L$I/lib -lcusolver 2>&1 | grep -iE "undefined|error" | head -5
LD_LIBRARY_PATH=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64 /tmp/revf
