#!/bin/bash
# Night queue 2026-12-11 on the GPU box: jobs from out/em/box_jobs89.txt, 4 at a time
cd ~/th-work
xargs -P 4 -L 1 bash -c 'out/em/$0 "$@"' < out/em/box_jobs89.txt
echo "QUEUE DONE $(date +%H:%M)"
