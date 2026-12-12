#!/bin/bash
# §91: fact and question codes for the 12,005 EC LII cells of 12% (k 3,600). Run on the Mac from the repo root.
export N_EC=12005
for s in 202 2222 2323 2424 2525; do
  for job in "3 9" "6 18" "10 20"; do
    set -- $job
    out/emb_venv/bin/python analysis/make_ec_codes.py text out/nous/mem$1.json 3600 $s out/em/p91_codes_f$1_s$s.json
    out/emb_venv/bin/python analysis/make_ec_codes.py probes out/nous/mem$1.json 3600 $s out/em/p91_probes_f$1_s$s.json llm/bench/t4_questions.json $2
  done
done
