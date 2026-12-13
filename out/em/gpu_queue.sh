#!/bin/bash
# One job at a time on the GPU box: gpu_queue.sh JOBS; runs the lines of JOBS in order (new lines may be added while it runs; a line "end" ends it).
# Every job holds the lock ~/gpu.lock, so a night started by llm/gpu_night.py waits for the job that runs and goes next. Stops at the first failure.
cd ~/th-104 || exit 1; n=0
while :; do
  j=$(sed -n "$((n+1))p" $1); [ -z "$j" ] && { sleep 20; continue; }; [ "$j" = end ] && break; n=$((n+1)); sleep 1
  flock ~/gpu.lock bash -c "echo \"start $j \$(date +%H:%M)\"; out/em/$j" < /dev/null || { echo "STOPPED at $j $(date)"; exit 1; }
done; echo "queue done $(date)"
