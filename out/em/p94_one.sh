#!/bin/bash
# §94 one run on the GPU box: p94_one.sh F SEED  (p89a_one.sh plus 40 CA3 groups and Schaffer in-degree 94)
cd ~/th-work; export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0
F=$1; s=$2; o=out/em/p94_f${F}_s$s
np=$(python3 -c "import json; print(len(json.load(open('out/em/p85_probes_f${F}_s$s.json'))['codes']))")
U=$((8*F)); L=$((12*F)); N=$((L + 2*np))
python3 replay_scaled.py --backend nestgpu $(cat hpc/flags/p67.flags) --n-patterns $F --n-groups 40 --schaffer-k 94 --ec-memories out/nous/mem$F.json \
  --sleep-until $U --lii-lv-learn-until $U --lesion-at $L --cue-from $L --n-swr $N --post-lesion-arms M:4,N:4 \
  --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p85_codes_f${F}_s$s.json --ec-cue-codes out/em/p85_probes_f${F}_s$s.json \
  --save-epoch-weights --seed $s --cortex-seed $s --out-hdf5 $o.h5 > $o.log 2>&1
echo "p94 F$F $s: $(grep -a 'Total wall\|Traceback' $o.log | tr '\n' ' ') $(date +%H:%M)"
