#!/bin/bash
# §109: p109_one.sh SEED [THREADS]: two nights as two separate runs. Night 1: facts A1, A2 only (the others are not known), 10 rounds.
# Night 2: new run of the same network, all codes, A1 and B replayed, 10 rounds. Joined weights, then the questions on the cortex alone.
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; s=$1; o=out/em/p109_s$s; R=${ROUNDS:-10}
$PY out/em/p109_prep.py $s $R || exit 1
F="$(cat hpc/flags/p67.flags) --n-patterns 10 --n-groups 40 --schaffer-k 94 --ec-memories out/nous/mem10.json --sleep-ca1-ec-gain 1.3 --save-epoch-weights --seed $s --cortex-seed $s --threads ${2:-3} $EXTRA"
for n in 1 2; do
  S=$(cat ${o}_n$n.sched); U=$(echo $S | tr ',' '\n' | wc -l | tr -d ' '); [ $n = 2 ] && N="--noise-seed $((s+100000))"
  [ -f ${o}_n$n.h5 ] || $PY replay_scaled.py $F $N --sleep-until $U --lii-lv-learn-until $U --lesion-at $U --cue-from $U --n-swr $U --sleep-schedule $S --ec-codes ${o}_n$n.codes \
    --post-lesion-arms M:4 --out-hdf5 ${o}_n$n.h5 > ${o}_n$n.log 2>&1 || { echo "p109 $s night $n FAILED"; tail -3 ${o}_n$n.log; exit 1; }
done
$PY analysis/join_nights.py $o.h5 ${o}_n1.h5 ${o}_n2.h5 || exit 1
U=$((R*13)); $PY cortex_probe.py $o.h5 ${o}_q.h5 --repeats 8 $F --sleep-until $U --lii-lv-learn-until $U --lesion-at $U --cue-from $U --n-swr $U --ec-codes ${o}_n2.codes --post-lesion-arms D${ARM1:-6}:4,M:4,N:4 \
  --ec-cue-codes out/em/p85_probes_f10_s$s.json > ${o}_q.log 2>&1 || { echo "p109 $s questions FAILED"; tail -3 ${o}_q.log; exit 1; }
echo "p109 $s: $(grep -ha 'Total wall' ${o}_n?.log | tr '\n' ' ') $(date +%H:%M)"
