#!/bin/bash
# §112 queue on the GPU box: p112_queue.sh WAIT_LOG "F SEED ROUNDS" ...; waits for "queue done" in WAIT_LOG, one run at a time, stops at the first failure
cd ~/th-104 || exit 1; w=$1; shift
until grep -qE "STOPPED|queue done" $w; do sleep 20; done
grep -q STOPPED $w && { echo "STOPPED: the queue before failed"; exit 1; }
for j in "$@"; do out/em/p112_one.sh $j || { echo "STOPPED at $j $(date)"; exit 1; }; done; echo "queue done $(date)"
