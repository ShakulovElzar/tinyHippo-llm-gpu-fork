#!/bin/bash
# §120 (c), weak side: three arms on the laptop CPU, the same questions: night at gain 1.3 (base), the same night with own EC LII cells taken out down to their number at gain 1.0 (thin), night at gain 1.0 (low). p120_cause.sh SEED
cd "$(dirname "$0")/../.."; s=$1; n=out/em/p115_f10_s${s}_l.h5; w=out/em/p120_g1.0_s${s}_l.h5; c=out/em/p91_codes_f10_s$s.json; t=out/em/p120_thin_s$s.h5
.venv/bin/python analysis/gain_band.py thin $c $n $t $w || exit 1
A="$(cat hpc/flags/p67.flags) --scale 12 --dg-scale 12 --n-patterns 10 --ec-memories out/nous/mem10.json --sleep-until 80 --lii-lv-learn-until 80 --lesion-at 80 --cue-from 80 --n-swr 80 --sleep-ca1-ec-gain 1.3 --ec-codes $c --seed $s --cortex-seed $s"
for a in base:$n thin:$t low:$w; do o=out/em/p120c_${a%%:*}_s${s}_q
  .venv/bin/python cortex_probe.py ${a#*:} $o.h5 --repeats 4 $A --post-lesion-arms M:4,N:4 --ec-cue-codes out/em/p91_probes_f10_s$s.json > $o.log 2>&1 || { echo "$o FAILED"; tail -3 $o.log; exit 1; }
  .venv/bin/python analysis/score_t4.py $o.h5; done
