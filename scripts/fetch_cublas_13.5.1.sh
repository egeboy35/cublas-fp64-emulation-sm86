#!/usr/bin/env bash
# Downloads ONLY libcublas from the CUDA 13.5.1 redistributables (803,143,824 bytes) into /root/lab.
# Nothing is installed system-wide; the toolkit and the Windows driver are untouched.
set -e
V=13.11.0.59
F=libcublas-linux-x86_64-$V-archive.tar.xz
SHA=ac479efa183ae2e7913b4fe13299ad5c093613b525f88e55433d9c7ffda04ed1
mkdir -p /root/lab/dl && cd /root/lab/dl
[ -f $F ] || curl -fL -C - -o $F https://developer.download.nvidia.com/compute/cuda/redist/libcublas/linux-x86_64/$F
echo "$SHA  $F" | sha256sum -c -
tar -xJf $F
echo "lib dir: /root/lab/dl/libcublas-linux-x86_64-$V-archive/lib"
