#!/usr/bin/env python3
"""How a text becomes a code, with the numbers in between, for the page /inside. usage (out/emb_venv/bin/python): signals.py TEXTS.json OUT.json
Same model, projection and rule as analysis/make_ec_codes.py (N_EC 12005, k 3601, seed 202); the page checks nothing, so the control is here: `code` must be equal to that program's."""
import base64
import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

N, K, SEED, SHOW = 12005, 3601, 202, 24      # SHOW: cells whose 384 weights the page gets too


def q(a, kind="i2"):
    m = float(np.abs(a).max()); top = np.iinfo(kind).max
    return dict(max=m, v=base64.b64encode(np.round(a / m * top).astype(kind).tobytes()).decode())


texts = json.load(open(sys.argv[1])); model = SentenceTransformer("all-MiniLM-L6-v2")
R = np.random.default_rng(SEED).standard_normal((N, 384)); out = []
for t, e in zip(texts, model.encode(texts, normalize_embeddings=True)):
    s = R @ e; code = np.sort(np.argsort(-s)[:K]); m = np.zeros(N, bool); m[code] = True
    out.append(dict(en=t, tokens=model.tokenizer.tokenize(t), emb=q(e), sig=q(s), thr=float(s[code].min()), cells=base64.b64encode(np.packbits(m).tobytes()).decode()))
json.dump(dict(texts=out, w=q(R[:SHOW])), open(sys.argv[2], "w"))
