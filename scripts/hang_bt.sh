#!/bin/bash
# run a binary, and if it is still running after 5 s, print a short backtrace and kill it
B=$1
$B > /tmp/hang_out.txt 2>&1 &
P=$!
sleep 5
if kill -0 $P 2>/dev/null; then
  echo "== still running after 5 s, backtrace:"
  gdb -p $P -batch -ex "bt 12" 2>/dev/null | grep -E '^#' | sed -E 's/\(.*\) at /() at /' | cut -c1-260
  kill $P
fi
echo "== output so far:"; cat /tmp/hang_out.txt
