#!/bin/bash
A=/usr/local/cuda-13.3/targets/x86_64-linux/include
B=/usr/local/cuda-13.5/targets/x86_64-linux/include
echo "=== sm_32 funnelshift in 13.5"
grep -n -A12 -E '__nv_fshl_clamp_impl|__nv_fshl_wrap_impl|__nv_fshr_clamp_impl|__nv_fshr_wrap_impl' $B/sm_32_intrinsics.hpp | head -80
echo "=== sm_32 funnelshift in 13.3"
grep -n -A6 -E '__funnelshift_(l|lc|r|rc)\(' $A/sm_32_intrinsics.hpp | head -40
echo "=== sm_61 dp in 13.5"
grep -n -A14 -E '__nv_idp4a_s_s_impl|__nv_idp2a_lo_s_s_impl' $B/sm_61_intrinsics.hpp | head -60
echo "=== tf32 diff"
diff $A/cuda_tf32.h $B/cuda_tf32.h | head -80
