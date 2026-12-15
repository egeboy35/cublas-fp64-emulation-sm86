#!/bin/bash
for i in $(seq 1 22); do grep -q finished /root/lab/hdr_fix.log && break; sleep 5; done
tail -6 /root/lab/hdr_fix.log
grep -E "tests|== CUDA|finished" /root/lab/run_evdx.log
