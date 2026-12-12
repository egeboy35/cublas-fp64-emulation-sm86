#!/bin/bash
apt-cache policy libcusparse-13-5 libcusparse-dev-13-5 2>&1 | head -20
apt-cache show libcusparse-dev-13-5 2>/dev/null | grep -E '^(Version|Size|Installed-Size|Depends)' | head -8
apt-cache show libcusparse-13-5 2>/dev/null | grep -E '^(Version|Size|Installed-Size)' | head -6
ls /usr/local/ | grep cuda
df -h / | tail -1
