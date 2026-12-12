#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get install -y --no-install-recommends libcusparse-13-5=12.9.8.2-1 libcusparse-dev-13-5=12.9.8.2-1 2>&1 | tail -5
ls -la /usr/local/cuda-13.5/lib64/ | grep -i cusparse
grep -E 'CUSPARSE_VER_(MAJOR|MINOR|PATCH|BUILD)' /usr/local/cuda-13.5/include/cusparse.h | head
