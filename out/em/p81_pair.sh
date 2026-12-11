#!/bin/bash
# §81 on the GPU box: runs in parallel. Each arg: ARM:SEED:H (C = capture, B = blocked; H = high pattern). Output out/em/p81_ARM_sSEED.h5
cd ~/th-work
export TINYHIPPO_GPU_GEN_POOL=1000000
base=$(cat hpc/flags/p67.flags)
for j in "$@"; do
  IFS=: read a s h <<< "$j"; prp=3; [ "$a" = B ] && prp=0
  lv=(0.25 0.25 0.25); lv[$h]=1; nm=$(IFS=,; echo "${lv[*]}")
  python3 replay_scaled.py --backend nestgpu $base --sleep-until 24 --lii-lv-learn-until 24 --post-lesion-arms M:4,N:4 \
    --cue-fracs 0.5,0.25 --n-swr 120 --lii-lv-eltp-tau 2000 --lii-lv-prp-threshold $prp --lii-lv-neuromod $nm \
    --seed $s --cortex-seed $s --out-hdf5 out/em/p81_${a}_s$s.h5 > out/em/p81_${a}_s$s.log 2>&1 &
done; wait
for j in "$@"; do IFS=: read a s h <<< "$j"; echo "$j: $(grep -a 'Total wall\|Traceback\|Error' out/em/p81_${a}_s$s.log | tr '\n' ' ')"; done
