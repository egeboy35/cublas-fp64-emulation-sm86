#!/bin/bash
# spec_rows.sh "<fn regex>" <type> <acc regex>: accuracy rows of fpmp_spec.rst for matching functions
cd /root/lab/cccl-main
git show HEAD:docs/libcudacxx/extended_api/fp/fpmp_spec.rst | awk -v F="$1" -v T="$2" -v A="$3" '
/\(([a-z0-9_]+)\)[ ]*$/ { match($0, /\(([a-z0-9_]+)\)[ ]*$/); fn = substr($0, RSTART+1, RLENGTH-2); gsub(/[ )]/, "", fn) }
/^Type: /     { ty = $2 }
/^Accuracy: / { ac = $0 }
/^(Input|Class|Domain|Range)/ { hdr = $0 }
fn ~ "^(" F ")$" && ty == T && ac ~ A && /[0-9]\.[0-9]+e[-+]/ { print fn " | " ty " | " substr(ac, 11) " | " $0 }' | cut -c1-170 | head -${4:-60}
