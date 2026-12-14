#!/usr/bin/env bash
# Downloads ONLY libcusolver, libcufft and libcurand from the CUDA 13.5.1 redistributables into /root/lab/dl.
# Nothing is installed system-wide.
set -e
cd /root/lab/dl
get() { # component version sha
  local f=$1-linux-x86_64-$2-archive.tar.xz
  [ -f $f ] || curl -fsSL -C - -o $f https://developer.download.nvidia.com/compute/cuda/redist/$1/linux-x86_64/$f
  echo "$3  $f" | sha256sum -c -
  [ -d ${f%.tar.xz} ] || tar -xJf $f
}
get libcurand 10.4.5.76 a0032471a9f3ea7b8c04b29c4666fb0e6c4139198334c5ba15943a86806d15cc
get libcufft 12.5.0.65 62ae0032784ab7f9288269ad6816952660c1ebd4374191df7286e0d20277efa4
get libcusolver 12.4.2.4 6d082851398f05b23c79f40eb43135e23e2bc324ccd9751d9880108294af7623
echo FETCH_DONE
