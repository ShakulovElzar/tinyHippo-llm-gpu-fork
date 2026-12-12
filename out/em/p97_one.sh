#!/bin/bash
# §97 one run on the Mac (CPU NEST): p97_one.sh F SEED K  (p95_one.sh with W 16 and Schaffer in-degree K, ungrouped)
cd "$(dirname "$0")/../.."
F=$1; s=$2; k=$3; U=$((8*F)); o=out/em/p97_f${F}_k${k}_s$s
.venv/bin/python replay_scaled.py $(cat hpc/flags/p67.flags) --n-patterns $F --ec-memories out/nous/mem$F.json \
  --schaffer-group-frac 0 --ca1-ec-group-frac 0 --cortex-group-frac 0 --mf-group-frac 0 --ec-ca3-group-frac 0 --dg-ec-cluster-sigma 0 \
  --ec-ca3-w 16 --schaffer-k $k --lii-lv-learn-until $U --lesion-at $U --cue-from $U --n-swr $((U+2)) --post-lesion-arms M:4 \
  --ec-codes out/em/p85_codes_f${F}_s$s.json --seed $s --cortex-seed $s --out-hdf5 $o.h5 > $o.log 2>&1
echo "p97 F$F K$k $s: $(grep -a 'Total wall\|Traceback\|error:' $o.log | tr '\n' ' ') $(date +%H:%M)"
