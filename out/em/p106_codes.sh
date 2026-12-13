#!/bin/bash
# §106 (plan 6): fact and question codes for 10, 15, 20 facts at 1% (k 300)
for s in 202 606 707 808 909; do for F in 10 15 20; do
  out/emb_venv/bin/python analysis/make_ec_codes.py text out/nous/mem$F.json 300 $s out/em/p106_codes_f${F}_s$s.json
  out/emb_venv/bin/python analysis/make_ec_codes.py probes out/nous/mem$F.json 300 $s out/em/p106_probes_f${F}_s$s.json llm/bench/t6_questions20.json 18
done; done
