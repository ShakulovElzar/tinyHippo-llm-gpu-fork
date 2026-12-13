#!/bin/bash
# §121 = §69 again with right connections: p121_one.sh h17|twin SEED (GPU box, one run at a time; 12%, DG 12%; CA3-mode sleep and --cortical-recall, so the default cue slots)
cd ~/th-104 || exit 1
export TINYHIPPO_GPU_GEN_POOL=1000000
o=out/em/p121_$1_s$2; X=""; [ $1 = twin ] && X="--no-stc-hook --no-mpfc-assoc"
python3 -u replay_scaled.py --backend nestgpu $(cat hpc/flags/h17.flags) --scale 12 --seed $2 $X --out-hdf5 $o.h5 > $o.log 2>&1 || { echo "p121 $* FAILED"; tail -3 $o.log; exit 1; }
[ $(grep -aic "maximum number of recorded spike times" $o.log) = 0 ] || { echo "p121 $* RUNAWAY (spike overflow)"; exit 1; }
echo "p121 $*: $(grep -a 'Total wall' $o.log) $(date +%H:%M)"; grep -aE "G2|specificity" $o.log | tail -4
