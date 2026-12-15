#!/usr/bin/env python3
"""WORKLOG 132: score of the test with codes on 10% of the EC LII cells (out/em/p132_one.sh), exact numbers.
Usage (repository root of the box copy): score_p132.py [SEED ...]   reads out/em/p132/{g2.0_sS_q,c30q30_g2.0_sS,c30q10_g2.0_sS}.h5,
out/em/p128_g2.0_sS_q.h5 (30% codes, weight 4) and out/em/p120_g2.0_sS_q.h5 (10 facts, 30% codes, the same gain)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_t4 import run
from score_p114 import signflip

S = sys.argv[1:] or ["2222", "2323", "2424", "2525"]; held = lambda F, r: F * (r["M"]["recall1"] - r["N"]["recall1"]) / (1 - r["N"]["recall1"]); R = []
for s in S:
    new, old, c1, c2, ten = (run(p) for p in (f"out/em/p132/g2.0_s{s}_q.h5", f"out/em/p128_g2.0_s{s}_q.h5", f"out/em/p132/c30q30_g2.0_s{s}.h5", f"out/em/p132/c30q10_g2.0_s{s}.h5", f"out/em/p120_g2.0_s{s}_q.h5"))
    R.append([new["M"]["recall1"], old["M"]["recall1"], c1["M"]["recall1"], c2["M"]["recall1"], held(20, new), held(10, ten), new["M"]["auc"], new["N"]["recall1"]])
    print(f"{s}: 10% codes {R[-1][0]:.3f} (no learning {R[-1][7]:.3f}, AUC {R[-1][6]:.2f}) | 30% codes, §128 {R[-1][1]:.3f} | C1 {R[-1][2]:.3f} | C2 {R[-1][3]:.3f} | "
          f"facts held: 20 facts, 10% codes {R[-1][4]:.1f}; 10 facts, 30% codes (§120) {R[-1][5]:.1f} | dose D1 {new['D1']['recall1']:.2f} D2 {new['D2']['recall1']:.2f} D4 {new['D4']['recall1']:.2f}")
R = np.array(R); g = R[:, 0] - R[:, 1]
print(f"(a) 10% codes - §128: mean {g.mean():+.4f}, above 0 on {(g > 0).sum()}/{len(g)}, sign-flip p {signflip(g):.4f} -> {'holds' if g.mean() >= .15 and (g > 0).all() else 'fails'}")
print(f"(b) facts held at 20 facts > at 10 facts on {(R[:, 4] > R[:, 5]).sum()}/{len(g)} -> {'holds' if (R[:, 4] > R[:, 5]).all() else 'fails'}")
for n, k in (("C1, old night, old questions, new weight", 2), ("C2, old night, 10% questions, new weight", 3)):
    c = R[:, k] - R[:, 1]; print(f"{n}: gain {c.mean():+.4f} = {c.mean() / g.mean():.3f} of the gain -> {'half or more: not credited to the night' if c.mean() >= g.mean() / 2 else 'less than half'}")
print(f"night alone, 10% codes - C1: {(R[:, 0] - R[:, 2]).mean():+.4f}, above 0 on {(R[:, 0] > R[:, 2]).sum()}/{len(g)}; 10% codes - C2: {(R[:, 0] - R[:, 3]).mean():+.4f}, above 0 on {(R[:, 0] > R[:, 3]).sum()}/{len(g)}")
print(f"(c) recall {R[:, 0].mean():.3f} (>= 0.80: {'yes' if R[:, 0].mean() >= .8 else 'no'}), AUC {R[:, 6].mean():.2f}")
