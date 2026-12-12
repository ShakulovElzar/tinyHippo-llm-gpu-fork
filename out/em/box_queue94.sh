#!/bin/bash
# §94 queue on the GPU box: F 10, then 6, then 3; 2 at a time
cd ~/th-work
for F in 10 6 3; do for s in 202 2222 2323 2424 2525; do echo "$F $s"; done; done | xargs -P 2 -L 1 out/em/p94_one.sh
echo "QUEUE94 DONE $(date +%H:%M)"
