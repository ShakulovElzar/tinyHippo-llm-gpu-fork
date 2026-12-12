#!/usr/bin/env python3
"""WORKLOG 83/85 (plan task 4): write --ec-codes / --ec-cue-codes files. One list of k EC LII cells per pattern or probe.
  random: make_ec_codes.py random N_PATTERNS K SEED OUT.json              (no text; NEST venv is fine)
  text:   make_ec_codes.py text MEM.json K SEED OUT.json                  (fact texts in slot order; needs out/emb_venv)
  probes: make_ec_codes.py probes MEM.json K SEED OUT.json QUESTIONS.json N_OFF
          questions of the facts in MEM (llm/bench/t4_questions.json keys = slot) and the first N_OFF off-topic
          questions (label -1), with the same projection as `text` for the same K and SEED.
Text codes: all-MiniLM-L6-v2 embedding -> Gaussian projection to the 1,000 EC LII cells (1%) -> top k (as §82)."""
import json
import os
import sys

import numpy as np

N_EC = int(os.environ.get("N_EC", 1000))   # EC LII cells: 1,000 at 1%, 12,005 at 12% (WORKLOG 91)
mode, src, k, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rng = np.random.default_rng(seed)
if mode == "random":
    codes = [sorted(rng.choice(N_EC, k, replace=False).tolist()) for _ in range(int(src))]
    json.dump(codes, open(out, "w"))
else:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    mem = sorted(json.load(open(src))["memories"], key=lambda m: m["slot"])
    R = rng.standard_normal((N_EC, 384))
    code = lambda texts: [sorted(np.argsort(-(R @ e))[:k].tolist())
                          for e in model.encode(texts, normalize_embeddings=True)]
    if mode == "text":
        codes = code([m["text"] for m in mem])
        json.dump(codes, open(out, "w"))
    else:
        Q = json.load(open(sys.argv[6]))
        text = [q for m in mem for q in Q["questions"][str(m["slot"])]]
        labels = [m["slot"] for m in mem for _ in Q["questions"][str(m["slot"])]]
        off = Q["off_topic"][:int(sys.argv[7])]
        codes = code(text + off)
        json.dump(dict(codes=codes, labels=labels + [-1] * len(off), text=text + off), open(out, "w"))
print(f"{out}: {len(codes)} codes of {k} cells")
