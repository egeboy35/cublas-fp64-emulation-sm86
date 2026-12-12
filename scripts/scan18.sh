#!/bin/bash
cd /root/lab/cccl-main
git sparse-checkout add cudax/include >/dev/null 2>&1
F=cudax/include/cuda/experimental/__random/mwc_engine.cuh
wc -l $F
grep -nE "template <|class |using |static constexpr|_CCCL_API|discard|seed|operator|__mul|__mod|return " $F | grep -v "^\s*//" | cut -c1-160 | head -70
git show HEAD:docs/cudax/random.rst | grep -vE '^\s*$|^\.\. ' | cut -c1-170 | head -40
