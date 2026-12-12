#!/bin/bash
# §89 B on the Mac (CPU NEST, both arms): p89b_mac.sh ARM SEED (C capture / B blocked); flags as p89b_one.sh, backend nest
cd "$(dirname "$0")/../.."
a=$1; s=$2; prp=3; [ "$a" = B ] && prp=0; o=out/em/p89bc_${a}_s$s
.venv/bin/python replay_scaled.py $(cat hpc/flags/p67.flags) --sleep-until 24 --lii-lv-learn-until 24 \
  --post-lesion-arms M:4,N:4 --cue-fracs 0.5,0.25 --n-swr 120 --lii-lv-eltp-tau 2000 --lii-lv-prp-threshold $prp \
  --lii-lv-neuromod 1,1,1 --seed $s --cortex-seed $s --out-hdf5 $o.h5 > $o.log 2>&1
echo "p89bc $a $s: $(grep -a 'Total wall\|Traceback\|error:' $o.log | tr '\n' ' ') $(date +%H:%M)"
