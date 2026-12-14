#!/usr/bin/env python3
"""WORKLOG 131 C: score of llm/bench/live_importance_pool.py. Usage (repository root): score_p131.py [SCALE=12] [SEED ...]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_p114 import signflip
scale, seeds = (sys.argv[1:] + ["12"])[0], sys.argv[2:] or [str(3838 + 101 * i) for i in range(12)]; C, O, M, F = [], [], [], {}
for s in seeds:
    d = json.loads(Path(f"out/llm_live/pool{scale}_s{s}.json").read_text()); c = np.array(d["facts"]) < 12; r, e = ({k: np.array(d[n][k]) for k in ("recall", "margin")} for n in ("importance", "equal")); x = r["recall"] - e["recall"]
    C.append(x[c].mean()); O.append(x[~c].mean()); M.append((r["margin"] - e["margin"])[c].mean())
    for i, v in zip(np.array(d["facts"])[c], x[c]): F.setdefault(int(i), []).append(v)
    print(f"{s}: critical {e['recall'][c].mean():.2f} -> {r['recall'][c].mean():.2f} ({C[-1]:+.2f}), others {e['recall'][~c].mean():.2f} -> {r['recall'][~c].mean():.2f} ({O[-1]:+.2f}), margin of the critical {M[-1]:+.3f}")
for n, v in (("critical, recall", C), ("critical, margin", M), ("others, recall", O)): v = np.array(v); print(f"{n}: mean change {v.mean():+.3f}, above 0 on {(v > 0).sum()}/{len(v)} seeds, sign-flip p {signflip(v):.4f}")
f = {i: np.mean(v) for i, v in sorted(F.items())}; print("per critical fact: " + " ".join(f"{i}:{v:+.2f}" for i, v in f.items()) + f" | above 0 for {sum(v > 0 for v in f.values())}/{len(f)}")
