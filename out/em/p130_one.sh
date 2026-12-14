#!/bin/bash
# §130 one run on the Mac (CPU NEST, 1%): p130_one.sh SEED W   five pairs of similar facts, wake only, 6 blocks per fact, no assigned places, EC LII -> DG weight W
cd "$(dirname "$0")/../.."; s=$1; w=$2; U=60; o=out/em/p130_w${w}_s$s
.venv/bin/python replay_scaled.py $(cat hpc/flags/p67.flags) --n-patterns 10 --n-groups 40 --schaffer-k 94 --ec-memories llm/bench/mem_pairs10.json \
  --schaffer-group-frac 0 --ca1-ec-group-frac 0 --cortex-group-frac 0 --mf-group-frac 0 --ec-ca3-group-frac 0 --dg-ec-cluster-sigma 0 \
  --w-ec-dg $w --lii-lv-learn-until $U --lesion-at $U --cue-from $U --n-swr $((U+2)) --post-lesion-arms M:4 \
  --ec-codes out/em/p105_codes_s$s.json --seed $s --cortex-seed $s --out-hdf5 $o.h5 > $o.log 2>&1
echo "p130 w$w $s: $(grep -a 'Total wall\|Traceback\|rror:' $o.log | tr '\n' ' ') $(date +%H:%M)"
