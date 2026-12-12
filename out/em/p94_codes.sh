#!/bin/bash
# §94: fact and question codes at 1% (k 300) for the fresh seeds; seed 202 exists from §85. Run on the Mac from the repo root.
for s in 2222 2323 2424 2525; do
  for job in "3 9" "6 18" "10 20"; do
    set -- $job
    out/emb_venv/bin/python analysis/make_ec_codes.py text out/nous/mem$1.json 300 $s out/em/p85_codes_f$1_s$s.json
    out/emb_venv/bin/python analysis/make_ec_codes.py probes out/nous/mem$1.json 300 $s out/em/p85_probes_f$1_s$s.json llm/bench/t4_questions.json $2
  done
done
