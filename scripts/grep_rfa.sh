#!/bin/bash
F=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cub/detail/rfa.cuh
wc -l $F
grep -n -i 'infinit\|isinf\|nan\|finite\|overflow\|renorm\|max_exp\|MAXINDEX\|limit\|zero\|signbit\|endurance\|ENDURANCE' $F | cut -c1-200 | head -70
