#!/bin/bash
# the rest of §91 (12%) and then §94 (1%), without the unused spare cue generators (WORKLOG 101: bit-identical, about 3 x faster); 2 at a time
cd ~/th-work; export TINYHIPPO_GPU_CUE_SLOTS=0
{ for s in 2424 2525; do echo "p91 10 $s"; done; for F in 6 3; do for s in 202 2222 2323 2424 2525; do echo "p91 $F $s"; done; done
  for s in 2323 2424 2525; do echo "p94 6 $s"; done; for s in 202 2222 2323 2424 2525; do echo "p94 3 $s"; done; } | xargs -P 2 -L 1 bash -c "out/em/\$0_one.sh \$1 \$2"
echo "QUEUE FAST DONE $(date +%H:%M)"
