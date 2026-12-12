#!/bin/bash
# §102 host-only damage table of a §91 run (12%, DG 1%): p102_damage.sh F SEED CUE_SLOTS
cd "$(dirname "$0")/../.."; export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=$3
F=$1; s=$2; np=$(.venv/bin/python -c "import json; print(len(json.load(open('out/em/p91_probes_f${F}_s$s.json'))['codes']))")
U=$((8*F)); L=$((12*F)); N=$((L + 2*np))
.venv/bin/python gpu_spike/block_bug_damage.py --backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 1 --n-patterns $F --ec-memories out/nous/mem$F.json \
  --sleep-until $U --lii-lv-learn-until $U --lesion-at $L --cue-from $L --n-swr $N --post-lesion-arms M:4,N:4 --sleep-ca1-ec-gain 1.3 \
  --ec-codes out/em/p91_codes_f${F}_s$s.json --ec-cue-codes out/em/p91_probes_f${F}_s$s.json --seed $s --cortex-seed $s --out-hdf5 /dev/null
