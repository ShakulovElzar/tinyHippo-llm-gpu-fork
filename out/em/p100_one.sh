#!/bin/bash
# §100 one run on the GPU box, 12% (DG 1%), 10 facts, recall against the rounds of sleep: p100_one.sh SEED
cd ~/th-work; export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0
F=10; s=$1; o=out/em/p100_s$s
np=$(python3 -c "import json; print(len(json.load(open('out/em/p91_probes_f${F}_s$s.json'))['codes']))")
U=$((8*F)); L=$((12*F)); N=$((L + 5*np))
python3 replay_scaled.py --backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 1 --n-patterns $F --ec-memories out/nous/mem$F.json \
  --sleep-until $U --lii-lv-learn-until $U --lesion-at $L --cue-from $L --n-swr $N --post-lesion-arms D1:4,D2:4,D4:4,M:4,N:4 \
  --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p91_codes_f${F}_s$s.json --ec-cue-codes out/em/p91_probes_f${F}_s$s.json \
  --seed $s --cortex-seed $s --out-hdf5 $o.h5 > $o.log 2>&1
echo "p100 $s: $(grep -a 'Total wall\|Traceback' $o.log | tr '\n' ' ') $(date +%H:%M)"
