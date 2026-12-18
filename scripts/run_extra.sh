cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/dl/libcusolver-linux-x86_64-12.4.2.4-archive
CB=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive
NV=/usr/local/cuda-13.5/bin/nvcc
echo "### QR build"
$NV -O2 -arch=sm_86 -I$I/include -I$CB/include -I/usr/local/cuda-13.3/include src/e35/qr_scale.cu -o /tmp/qr135 -L$I/lib -L$CB/lib -lcusolver -lcublas 2>&1 | head
$NV -O2 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e35/qr_scale.cu -o /tmp/qr133 -L/usr/local/cuda-13.3/lib64 -lcusolver -lcublas 2>&1 | head
echo "=== QR 13.5.1"; LD_LIBRARY_PATH=$I/lib:$CB/lib:/usr/local/cuda-13.5/lib64 /tmp/qr135 2>&1 | tee results/e35_qr_scale_135.txt
echo "=== QR 13.3";   LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64:/usr/local/cuda-13.5/lib64 /tmp/qr133 2>&1 | tee results/e35_qr_scale_133.txt
echo "### EMU build (13.11 archive only)"
$NV -O2 -arch=sm_86 -I$CB/include src/e35/emu_adversarial.cu -o /tmp/emu135 -L$CB/lib -lcublas 2>&1 | head
echo "=== EMU 13.11"; LD_LIBRARY_PATH=$CB/lib:/usr/local/cuda-13.5/lib64 /tmp/emu135 2>&1 | tee results/e35_emu_adversarial.txt
