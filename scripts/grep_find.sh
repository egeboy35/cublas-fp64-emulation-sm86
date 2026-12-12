#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
F=$I/cub/device/device_find.cuh
grep -n -E "LowerBoundSortedValues|UpperBoundSortedValues|LowerBound\(|UpperBound\(|static cudaError_t|template <|//! @rst|//! \.\. |Preconditions|precondition|sorted" $F | head -80
echo "=========== doc block of LowerBoundSortedValues"
awk '/LowerBoundSortedValues/{f=1} f{print; n++} n>120{exit}' $F | head -160
