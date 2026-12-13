#!/bin/bash
# §110 / §111 queue on the GPU box: p110_queue.sh "forget SEED" "pairs SEED" ...; waits for the §104 queue, one run at a time, stops at the first failure
cd ~/th-104 || exit 1
until grep -qE "STOPPED|queue done" out/em/p104_q2.log; do sleep 20; done
grep -q STOPPED out/em/p104_q2.log && { echo "STOPPED: the queue before failed"; exit 1; }
for j in "$@"; do out/em/p110_one.sh $j || { echo "STOPPED at $j $(date)"; exit 1; }; done; echo "queue done $(date)"
