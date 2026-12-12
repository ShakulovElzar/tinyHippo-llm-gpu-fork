#!/bin/bash
# §103 (plan 5.2), 1%, CPU: p103_one.sh SEED [THREADS]: sleep of 60 + 140 events, then the questions on the cortex alone (8 times each)
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; s=$1; o=out/em/p103_s$s; U=200
F="$(cat hpc/flags/p67.flags) --n-patterns 10 --n-groups 40 --schaffer-k 94 --ec-memories out/nous/mem10.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --sleep-schedule $($PY out/em/p103_sched.py $s) \
 --ec-codes out/em/p85_codes_f10_s$s.json --save-epoch-weights --seed $s --cortex-seed $s --threads ${2:-3}"
$PY replay_scaled.py $F --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1
$PY cortex_probe.py $o.h5 ${o}_q.h5 --repeats 8 $F --post-lesion-arms D6:4,M:4,N:4 --ec-cue-codes out/em/p85_probes_f10_s$s.json > ${o}_q.log 2>&1
echo "p103 $s: $(grep -a 'Total wall\|Traceback\|rror:' $o.log ${o}_q.log | tr '\n' ' ') $(date +%H:%M)"
