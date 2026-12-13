#!/bin/bash
# §104 queue on the GPU box: p104_queue.sh "F SEED" "F SEED" ... ; one run at a time, stops at the first failed run
cd ~/th-104 || exit 1
for j in "$@"; do out/em/p104_one.sh $j || { echo "STOPPED at $j $(date)"; exit 1; }; done; echo "queue done $(date)"
