#!/bin/bash
# §89 A one run on the GPU box: p85_one.sh F SEED  (F facts; needs codes/probes files made on the Mac: out/em/p85_{codes,probes}_fF_sSEED.json)
cd ~/th-work; export TINYHIPPO_GPU_GEN_POOL=1000000
F=$1; s=$2
np=$(python3 -c "import json; print(len(json.load(open('out/em/p85_probes_f${F}_s$s.json'))['codes']))")
U=$((8*F)); L=$((12*F)); N=$((L + 2*np))
python3 replay_scaled.py --backend nestgpu $(cat hpc/flags/p67.flags) --n-patterns $F --ec-memories out/nous/mem$F.json \
  --sleep-until $U --lii-lv-learn-until $U --lesion-at $L --cue-from $L --n-swr $N --post-lesion-arms M:4,N:4 \
  --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p85_codes_f${F}_s$s.json --ec-cue-codes out/em/p85_probes_f${F}_s$s.json \
  --save-epoch-weights --seed $s --cortex-seed $s --out-hdf5 out/em/p89_f${F}_s$s.h5 > out/em/p89_f${F}_s$s.log 2>&1
echo "p89 F$F $s: $(grep -a 'Total wall\|Traceback' out/em/p89_f${F}_s$s.log | tr '\n' ' ') $(date +%H:%M)"
