#!/bin/bash
# §137b one run on the Mac (CPU NEST): p137b_one.sh F SEED  (p137_one.sh with CA3 -> CA3 x0.25 and Schaffer x0.5)
cd "$(dirname "$0")/../.."
F=$1; s=$2; U=$((8*F)); o=out/em/p137b_f${F}_s$s
.venv/bin/python replay_scaled.py $(cat hpc/flags/p67.flags) --n-patterns $F --ec-memories out/nous/mem$F.json \
  --schaffer-group-frac 0 --ca1-ec-group-frac 0 --cortex-group-frac 0 --mf-group-frac 0 --ec-ca3-group-frac 0 --dg-ec-cluster-sigma 0 \
  --ec-ca3-w 16 --schaffer-k 30 --ca3-rec-scale 0.25 --schaffer-w-scale 0.5 --lii-lv-learn-until $U --lesion-at $U --cue-from $U --n-swr $((U+2)) --post-lesion-arms M:4 \
  --ec-codes out/em/p85_codes_f${F}_s$s.json --seed $s --cortex-seed $s --out-hdf5 $o.h5 > $o.log 2>&1
echo "p137b F$F $s: $(grep -a 'Total wall\|Traceback\|error:' $o.log | tr '\n' ' ') $(date +%H:%M)"
