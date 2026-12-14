cd /mnt/c/Users/egeme/cuda135-lab/repo
NV=/usr/local/cuda-13.5/bin/nvcc
for v in ilogb:/root/lab/wt-ilogb cdiv:/root/lab/wt-cdiv both:/root/lab/wt-both; do
  n=${v%%:*}; d=${v#*:}
  echo "=== $n ($(cd $d && git log --oneline -1 | cut -c1-60))"
  $NV -std=c++20 -arch=sm_86 -DCONSTEXPR_TEST=1 -I$d/libcudacxx/include src/e31/cdiv_constexpr.cu -o /tmp/cdce 2>&1 | grep -E 'error' | head -4 && true
  [ -x /tmp/cdce ] && /tmp/cdce; rm -f /tmp/cdce
  $NV -std=c++17 -arch=sm_86 -I$d/libcudacxx/include src/e31/cdiv_constexpr.cu -o /tmp/cdrt 2>&1 | grep error | head -3
  /tmp/cdrt; rm -f /tmp/cdrt
done
