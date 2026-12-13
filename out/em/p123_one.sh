#!/bin/bash
# §123: capture on EC LII -> EC LV from the recorded §115 night, questions on the cortex alone (laptop CPU): p123_one.sh SEED
cd "$(dirname "$0")/../.."; s=$1; n=out/em/p115_f10_s${s}_l.h5
A="$(cat hpc/flags/p67.flags) --scale 12 --dg-scale 12 --n-patterns 10 --ec-memories out/nous/mem10.json --sleep-until 80 --lii-lv-learn-until 80 --lesion-at 80 --cue-from 80 --n-swr 80 --sleep-ca1-ec-gain 1.3 \
 --ec-codes out/em/p91_codes_f10_s$s.json --seed $s --cortex-seed $s"
for a in C:3 B:0; do o=out/em/p123_${a%:*}_s$s
  .venv/bin/python analysis/relearn_stc.py $n $o.h5 2000 ${a#*:} 6200 || exit 1
  .venv/bin/python cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $A --post-lesion-arms M:4,N:4 --ec-cue-codes out/em/p91_probes_f10_s$s.json > ${o}_q.log 2>&1 || { echo "$o FAILED"; tail -3 ${o}_q.log; exit 1; }
  .venv/bin/python analysis/score_t4.py ${o}_q.h5; done
