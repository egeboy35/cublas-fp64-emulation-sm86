#!/bin/bash
cd /root/lab/cccl-main || exit 1
git status --short | head
git ls-tree -r origin/main --name-only | grep -iE 'nextafter|c\.math/(rounding|cmath\.pass)' | head
git ls-tree -r origin/main --name-only | grep -E 'libcudacxx/test/libcudacxx/std/numerics/c.math/' | head -40
