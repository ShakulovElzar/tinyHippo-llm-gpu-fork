#!/bin/bash
# §100 after the §91 / §94 queue, on the checked GPU path (no generator sharing); code frozen in ~/th-100; 2 at a time
cd ~/th-100
while kill -0 $1 2>/dev/null; do sleep 20; done
printf '%s\n' 2626 2727 2828 2929 | xargs -P 2 -n 1 out/em/p100_one.sh
echo "QUEUE100 DONE $(date +%H:%M)"
