#!/bin/bash
# §89 B one run on the GPU box: p89b_one.sh ARM SEED H (C capture / B blocked; H = high pattern)
cd ~/th-work; export TINYHIPPO_GPU_GEN_POOL=1000000
a=$1; s=$2; h=$3; prp=3; [ "$a" = B ] && prp=0
nm=1,1,1
python3 replay_scaled.py --backend nestgpu $(cat hpc/flags/p67.flags) --sleep-until 24 --lii-lv-learn-until 24 \
  --post-lesion-arms M:4,N:4 --cue-fracs 0.5,0.25 --n-swr 120 --lii-lv-eltp-tau 2000 --lii-lv-prp-threshold $prp \
  --lii-lv-neuromod $nm --seed $s --cortex-seed $s --out-hdf5 out/em/p89b_${a}_s$s.h5 > out/em/p89b_${a}_s$s.log 2>&1
echo "p89b $a $s: $(grep -a 'Total wall\|Traceback' out/em/p89b_${a}_s$s.log | tr '\n' ' ') $(date +%H:%M)"
