#!/usr/bin/env python3
"""WORKLOG §82 (task 4, step 1): text -> all-MiniLM-L6-v2 -> random projection -> top-k EC LII code; overlap of question
codes with fact codes. Run with out/emb_venv/bin/python (sentence-transformers is not in the NEST venv)."""
import json

import numpy as np
from sentence_transformers import SentenceTransformer

N_EC, SEEDS = 1000, range(8)
facts = [m["text"] for m in json.load(open("out/nous/mem10.json"))["memories"]]
Q = json.load(open("llm/bench/t4_questions.json"))
qs = [(int(k), q) for k, v in Q["questions"].items() for q in v]
off = Q["off_topic"]
m = SentenceTransformer("all-MiniLM-L6-v2")
F = m.encode(facts, normalize_embeddings=True)
E = m.encode([q for _, q in qs], normalize_embeddings=True)
O = m.encode(off, normalize_embeddings=True)
y = np.array([k for k, _ in qs])


def auc(pos, neg):
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


cos = E @ F.T
print(f"cosine baseline: recall@1 {np.mean(cos.argmax(1) == y):.3f}, own > best other "
      f"{np.mean(cos[np.arange(len(y)), y] > np.where(np.eye(10)[y] > 0, -9, cos).max(1)):.3f}, "
      f"off-topic AUC {auc(cos.max(1), (O @ F.T).max(1)):.3f}")
pair = np.isin(y, [7, 9])
for k in (50, 100, 200):
    r = []
    for s in SEEDS:
        R = np.random.default_rng(s).standard_normal((N_EC, F.shape[1]))
        code = lambda X: np.argsort(-(X @ R.T), axis=1)[:, :k]
        cf, cq, co = code(F), code(E), code(O)
        ov = lambda A: np.array([[len(np.intersect1d(a, b)) / k for b in cf] for a in A])
        V, VO = ov(cq), ov(co)
        own = V[np.arange(len(y)), y]
        oth = np.where(np.eye(10)[y] > 0, -1, V).max(1)
        r.append((np.mean(V.argmax(1) == y), np.mean(own > oth), own.mean(), oth.mean(),
                  np.mean(V[pair].argmax(1) == y[pair]), auc(V.max(1), VO.max(1)), np.mean(own) - np.mean(oth)))
    r = np.array(r)
    print(f"k {k}: recall@1 {r[:,0].mean():.3f} (min {r[:,0].min():.3f}), own > best other {r[:,1].mean():.3f}, "
          f"own {r[:,2].mean():.3f} vs best other {r[:,3].mean():.3f}, m7/m9 recall {r[:,4].mean():.3f}, "
          f"off-topic AUC {r[:,5].mean():.3f}")
    if k == 100:
        rec, win, gap = r[:, 0].mean(), r[:, 1].mean(), r[:, 6].mean()
print("VERDICT:", "PASS" if rec >= 0.80 and win >= 0.90 else "FAIL" if gap <= 0 else "weak")
