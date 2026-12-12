#!/bin/bash
cd /root/lab/cccl-main
D="git show HEAD:docs/libcudacxx/extended_api/fp"
# one line per table row: operation | level | bound | holds for
$D/fpmp_error_bounds.rst | sed -n '137,544p' | awk '
/^   \* - /{ if (row) print row; row=substr($0,8); n=0; next }
/^     - /{ n++; if (n<=2 || n==4) row=row " | " substr($0,8); next }
/^[^ ]/{ if (row) print row; row=""; if ($0 !~ /^[-=.]/) print "## " $0 }
END{ if (row) print row }' | cut -c1-230 | head -60
echo "== API names"
$D/fpmp_spec.rst | grep -oE "\bcuda::(std::)?[a-z_0-9]+\b" | sort | uniq -c | sort -rn | head -40 | awk '{printf "%s ", $2}'; echo
$D/fpmp.rst | grep -oE "fp(32|64)mp2(_[a-z]+)?" | sort -u | tr '\n' ' '; echo
