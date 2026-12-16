cd /mnt/c/Users/egeme/cuda135-lab/repo
NV=/usr/local/cuda-13.5/bin/nvcc
# cufft: use the 13.3 toolkit libs (cufft not in the 13.5.1 redist set we fetched); this is the installed cufft
$NV -O2 -arch=sm_86 -I/usr/local/cuda-13.3/include src/e33/fft_real.cu -o /tmp/fftr -L/usr/local/cuda-13.3/lib64 -lcufft 2>&1 | grep -E "error" -A2 | head
echo "== cuFFT (installed 13.3 toolkit)"; LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 /tmp/fftr 2>&1 | tee results/e33_fft_real.txt | tail -40
