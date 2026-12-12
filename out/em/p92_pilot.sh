#!/bin/bash
# §92 pilot on the GPU box: p92_pilot.sh F G K  (as p90_pilot.sh, plus Schaffer in-degree K; sleep blocks only, seed 202)
cd ~/th-work; export TINYHIPPO_GPU_GEN_POOL=1000000
F=$1; G=$2; K=$3; s=202; U=$((8*F)); o=out/em/p92_f${F}_g${G}_k${K}_s$s
python3 replay_scaled.py --backend nestgpu $(cat hpc/flags/p67.flags) --n-patterns $F --n-groups $G --schaffer-k $K --ec-memories out/nous/mem$F.json \
  --sleep-until $U --lii-lv-learn-until $U --lesion-at $((U+2)) --cue-from $((U+2)) --n-swr $((U+10)) --post-lesion-arms M:4,N:4 \
  --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p85_codes_f${F}_s$s.json \
  --seed $s --cortex-seed $s --out-hdf5 $o.h5 > $o.log 2>&1
echo "p92 F$F G$G K$K: $(grep -a 'Total wall\|Traceback' $o.log | tr '\n' ' ') $(date +%H:%M)"
