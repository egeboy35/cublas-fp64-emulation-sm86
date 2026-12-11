#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include
grep -n -i "recapture" $I/cuda.h $I/cuda_runtime_api.h | cut -c1-180 | head -20
L=$(grep -n "CUresult CUDAAPI cuStreamBeginRecaptureToGraph" $I/cuda.h | head -1 | cut -d: -f1)
[ -n "$L" ] && sed -n "$((L-90)),$((L+2))p" $I/cuda.h
