#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/std/__cmath
grep -n '__is_nvfp16_v\|__is_extended_fp\|nvbf16\|nvfp16' remainder.h modulo.h fdim.h min_max.h exponential_functions.h rounding_functions.h copysign.h | grep -n 'API\|REQUIRES' | cut -c1-200 | head -60
echo ===
grep -rn 'nextafter\|nexttoward' --include=*.h -l .. | head
grep -n 'API.*nextafter\|API.*nexttoward\|API.*frexp\|API.*modf\|API.*remquo\|API.*lround\|API.*lrint' *.h | cut -c1-200 | head -40
