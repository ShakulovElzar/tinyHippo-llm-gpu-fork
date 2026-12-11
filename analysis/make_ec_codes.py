#!/usr/bin/env python3
"""WORKLOG 83 (plan task 4): write an --ec-codes file. One list of k EC LII cells per pattern.
  random: make_ec_codes.py random N_PATTERNS K SEED OUT.json       (no text; NEST venv is fine)
  text:   make_ec_codes.py text MEM.json K SEED OUT.json           (fact texts in slot order; needs out/emb_venv)
Text codes: all-MiniLM-L6-v2 embedding -> Gaussian projection to the 1,000 EC LII cells (1%) -> top k (as §82)."""
import json
import sys

import numpy as np

N_EC = 1000
mode, src, k, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rng = np.random.default_rng(seed)
if mode == "random":
    codes = [sorted(rng.choice(N_EC, k, replace=False).tolist()) for _ in range(int(src))]
else:
    from sentence_transformers import SentenceTransformer
    mem = sorted(json.load(open(src))["memories"], key=lambda m: m["slot"])
    E = SentenceTransformer("all-MiniLM-L6-v2").encode([m["text"] for m in mem], normalize_embeddings=True)
    R = rng.standard_normal((N_EC, E.shape[1]))
    codes = [sorted(np.argsort(-(R @ e))[:k].tolist()) for e in E]
json.dump(codes, open(out, "w"))
ov = [[len(set(a) & set(b)) for b in codes] for a in codes]
print(f"{out}: {len(codes)} codes of {k} cells; pairwise overlap {ov}")
