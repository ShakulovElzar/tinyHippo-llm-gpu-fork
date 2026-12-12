#!/bin/bash
# §88 one run on the GPU box: p88_one.sh ARM SEED (R ring / K random codes, k 300, code seed = SEED)
cd ~/th-work; export TINYHIPPO_GPU_GEN_POOL=1000000
a=$1; s=$2; extra=""
if [ "$a" = K ]; then python3 analysis/make_ec_codes.py random 3 300 $s out/em/codes_p88_s$s.json; extra="--ec-codes out/em/codes_p88_s$s.json"; fi
python3 replay_scaled.py --backend nestgpu $(cat hpc/flags/p67.flags) --sleep-until 24 --post-lesion-arms M:4,N:4,S:4 \
  --sleep-ca1-ec-gain 1.3 $extra --seed $s --cortex-seed $s --out-hdf5 out/em/p88_${a}_s$s.h5 > out/em/p88_${a}_s$s.log 2>&1
echo "p88 $a $s: $(grep -a 'Total wall\|Traceback' out/em/p88_${a}_s$s.log | tr '\n' ' ') $(date +%H:%M)"
