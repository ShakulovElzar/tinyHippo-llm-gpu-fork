#!/usr/bin/env python3
"""WORKLOG 122: the ladder 10, 12, 14, 16 facts at 12%, true DG; the edge by the registered rule, exact numbers.
Usage (repository root of the box copy): score_p122.py [PREFIX]   PREFIX p122 (main, eta 0.1) or p122_eta0.5 (secondary);
reads out/em/PREFIX_fF_sS_q.h5 for F in 10, 12, 14, 16 and S in 2222, 2323, 2424, 2525"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_t4 import run

P = sys.argv[1] if len(sys.argv) > 1 else "p122"; LADDER, S = (10, 12, 14, 16), ("2222", "2323", "2424", "2525")
held = lambda F, m, n: F * (m - n) / (1 - n); mean_m, edge, above10 = {}, None, False
for F in LADDER:
    r = [run(f"out/em/{P}_f{F}_s{s}_q.h5") for s in S]; M = np.array([x["M"]["recall1"] for x in r]); N = np.array([x["N"]["recall1"] for x in r])
    dose = {d: np.mean([x[d]["recall1"] for x in r]) for d in ("D1", "D2", "D4") if d in r[0]}
    mean_m[F] = M.mean(); H = held(F, M, N)
    print(f"F {F}: recall per seed {' '.join(f'{m:.3f}' for m in M)}, mean {M.mean():.3f} | no learning {N.mean():.3f} | facts held {H.mean():.2f} "
          f"({' '.join(f'{h:.1f}' for h in H)}) | AUC {np.mean([x['M']['auc'] for x in r]):.2f}"
          + (" | dose " + " ".join(f"{d} {v:.2f}" for d, v in dose.items()) + f" D8 {M.mean():.2f}" if dose else ""))
    if all(mean_m[f] >= .8 for f in LADDER if f <= F): edge = F
    if F >= 12 and M.mean() >= .8 and (M >= .7).all(): above10 = True
print(f"edge (largest F with mean >= 0.80 and every smaller F >= 0.80): {edge if edge else 'below 10'}")
print(f"more than ten (F >= 12 with mean >= 0.80 and every seed >= 0.70): {'yes' if above10 else 'no'}")
