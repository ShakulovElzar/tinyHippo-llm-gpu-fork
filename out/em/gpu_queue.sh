#!/bin/bash
# One job at a time on the GPU box: gpu_queue.sh WAIT_LOG JOBS; waits for "queue done" in WAIT_LOG, then runs the lines of JOBS in order (new lines may be
# added while it runs; a line "end" ends it). Stops at the first failure.
cd ~/th-104 || exit 1; n=0
until grep -qE "STOPPED|queue done" $1; do sleep 20; done
grep -q STOPPED $1 && { echo "STOPPED: the queue before failed"; exit 1; }
while :; do
  j=$(sed -n "$((n+1))p" $2); [ -z "$j" ] && { sleep 20; continue; }; [ "$j" = end ] && break; n=$((n+1))
  echo "start $j $(date +%H:%M)"; out/em/$j < /dev/null || { echo "STOPPED at $j $(date)"; exit 1; }
done; echo "queue done $(date)"
