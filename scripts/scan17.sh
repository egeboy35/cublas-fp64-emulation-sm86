#!/bin/bash
cd /root/lab/cccl-main
git log -1 --format='%h %s' --grep="Multiply-With-Carry" 
git show --stat --format='%h %s' $(git log -1 --format=%h --grep="Multiply-With-Carry") | head -20
