#!/bin/bash
# §105 (plan 5.3), 1%, CPU: p105_one.sh SEED [THREADS]: 5 pairs of similar facts, 8 rounds of sleep, questions 8 times on the cortex alone
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; s=$1; o=out/em/p105_s$s; U=80
F="$(cat hpc/flags/p67.flags) --n-patterns 10 --n-groups 40 --schaffer-k 94 --ec-memories llm/bench/mem_pairs10.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p105_codes_s$s.json --save-epoch-weights --seed $s --cortex-seed $s --threads ${2:-3}"
$PY replay_scaled.py $F --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1
$PY cortex_probe.py $o.h5 ${o}_q.h5 --repeats 8 $F --post-lesion-arms D1:4,D2:4,D4:4,M:4,N:4 --ec-cue-codes out/em/p105_probes_s$s.json > ${o}_q.log 2>&1
echo "p105 $s: $(grep -a 'Total wall\|Traceback\|rror:' $o.log ${o}_q.log | tr '\n' ' ') $(date +%H:%M)"
