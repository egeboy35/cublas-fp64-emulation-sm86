#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/__fp
F=$(grep -ln 'int32_t __double2int_rn(fpemu<' *.h)
echo $F
sed -n '1248,1251p;1313,1316p;1466,1469p' $F
grep -n '__double2int_rn(fpemu_unpacked\|__double2float(fpemu_unpacked' $F
