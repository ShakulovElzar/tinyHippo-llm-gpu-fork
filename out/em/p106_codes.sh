#!/bin/bash
# §106 (plan 6): fact and question codes for F facts and G CA3 groups at 1%: p106_codes.sh F G N_EC_LII SEED...
# The model rounds EC LII to a multiple of G: 1,000 cells at G 40, 960 at G 80, 1,020 at G 60. Codes take 30% of the cells.
cd "$(dirname "$0")/../.."; F=$1; G=$2; export N_EC=$3; k=$((N_EC*3/10)); shift 3
for s in "$@"; do
  out/emb_venv/bin/python analysis/make_ec_codes.py text out/nous/mem$F.json $k $s out/em/p106_codes_f${F}_g${G}_s$s.json
  out/emb_venv/bin/python analysis/make_ec_codes.py probes out/nous/mem$F.json $k $s out/em/p106_probes_f${F}_g${G}_s$s.json llm/bench/t6_questions20.json 18
done
