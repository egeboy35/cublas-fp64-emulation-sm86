#!/bin/bash
for p in libcusparse-13-5 libcusparse-dev-13-5 libcufft-13-5 libcurand-13-5 libcurand-dev-13-5 libcusolver-13-5; do
  apt-cache show $p 2>/dev/null | grep -E '^(Package|Version|Size|Installed-Size)' | tr '\n' ' '; echo
done
