#!/bin/bash
# Compile every public libcu++ header host-only with g++, with and without CCCL_DISABLE_INT128_SUPPORT.
# usage: hdr_sweep.sh <cccl root> <tag> [extra g++ flags]
ROOT=$1; TAG=$2; shift 2
INC=$ROOT/libcudacxx/include
OUT=/root/lab/hdr_$TAG; rm -rf $OUT; mkdir -p $OUT
cd $INC
ls -p cuda | grep -v / | sed 's#^#cuda/#' > $OUT/list
ls -p cuda/std | grep -v / | sed 's#^#cuda/std/#' >> $OUT/list
export INC OUT
one() {
  h=$1; f=$(echo $h | tr / _)
  for mode in base noi128; do
    d=""; [ $mode = noi128 ] && d="-DCCCL_DISABLE_INT128_SUPPORT"
    echo "#include <$h>" | g++ -std=c++17 -fsyntax-only -x c++ - -I$INC -I/usr/local/cuda-13.5/include $d "${@:2}" > $OUT/$f.$mode.log 2>&1 \
      && echo "$h $mode OK" || echo "$h $mode FAIL"
  done
}
export -f one
cat $OUT/list | xargs -P 6 -I{} bash -c 'one {} '"$*" > $OUT/summary.txt
sort $OUT/summary.txt -o $OUT/summary.txt
echo "headers: $(wc -l < $OUT/list)"
echo "base FAIL: $(grep -c 'base FAIL' $OUT/summary.txt)  noi128 FAIL: $(grep -c 'noi128 FAIL' $OUT/summary.txt)"
grep "noi128 FAIL" $OUT/summary.txt | head -40
