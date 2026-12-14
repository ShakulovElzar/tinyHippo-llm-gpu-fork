#!/usr/bin/env python3
"""WORKLOG 129: the non-spiking twin of §126 taught by the weak sleep events of the model: an event wakes only a share `own` of the fact's
EC LII cells and a share `leak` of the other cells. Usage (repository root): twin_weak.py DIR [map]"""
import json, sys
import numpy as np
from twin_test import onehot, NE, NL, K, ETA, REP
d = sys.argv[1]


def recall(F, seed, own, leak, fixed, noises, stops=(8,)):
    """{(rounds, noise): recall@1}; own 1, leak 0 = the twin of §126"""
    n = "p91_{}_f10_s%d" if F == 10 else "p112_{}_f20_s%d"; n = f"{d}/{n % seed}.json"
    r = np.random.default_rng(seed); q = json.load(open(n.format("probes"))); l = np.array(q["labels"]); Q = onehot(q["codes"])[l >= 0]; l = np.tile(l[l >= 0], REP)
    X = onehot(json.load(open(n.format("codes")))); T = (r.random((F, NL)) < .3).astype(np.float32); pre = r.integers(0, NE, (NL, K)); w = np.ones((NL, K), np.float32)
    event = lambda p: (r.random(NE) < np.where(X[p] > 0, own, leak)).astype(np.float32)
    fix = [event(p) for p in range(F)]; Tc = T - T.mean(0); Tc -= Tc.mean(1, keepdims=True); Tc /= np.linalg.norm(Tc, axis=1, keepdims=True); out = {}; mx = None
    for k in range(1, max(stops) + 1):
        for p in range(F):
            x = fix[p] if fixed else event(p)
            if mx is None: mx, my = x.copy(), T[p].copy()
            ex, ey = x - mx, T[p] - my; w = np.clip(w + ETA * (ex - ex.mean())[pre] * (ey - ey.mean())[:, None], .1, 1.9); mx += .1 * ex; my += .1 * ey
        if k in stops:
            D0 = np.tile(np.stack([(w * x[pre]).sum(1) for x in Q]), (REP, 1)); g = np.random.default_rng(seed + 1).standard_normal(D0.shape)
            for s in noises:
                D = D0 + s * g; D -= D.mean(0); D -= D.mean(1, keepdims=True); out[k, s] = float(((D @ Tc.T).argmax(1) == l).mean())
    return out


if __name__ == "__main__" and len(sys.argv) > 2:   # map: 20 facts, noise 35, own share x rounds
    for own in (.10, .13, .16, .19, .25, .32):
        R = np.array([[recall(20, z, own, .029, fixed, (35,), (8, 16))[k, 35] for k in (8, 16)] for fixed in (True, False) for z in (2222, 2323, 2424, 2525)]).reshape(2, 4, 2).mean(1)
        print(f"own {own:.2f}: 8 rounds {R[0, 0]:.2f} / {R[1, 0]:.2f}, 16 rounds {R[0, 1]:.2f} / {R[1, 1]:.2f} (fixed / fresh cells)", flush=True)
elif __name__ == "__main__":
    W10, W20, SEEDS, grid = (.19, .026), (.10, .029), (2222, 2323, 2424, 2525), (10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 100, 120, 150)
    for fixed in (True, False):
        c = recall(10, 202, *W10, fixed, grid); s = min(grid, key=lambda v: abs(c[8, v] - .90))
        print(f"{'fixed' if fixed else 'fresh'} cells, seed 202, 10 facts, noise: recall " + " ".join(f"{v}:{c[8, v]:.2f}" for v in grid) + f" -> noise {s}", flush=True)
        for name, F, e in (("10 facts, own 19%", 10, W10), ("20 facts, own 10%", 20, W20), ("20 facts, own 19%", 20, (.19, .029))):
            R = np.array([[recall(F, z, *e, fixed, (s,), (1, 2, 4, 8))[k, s] for k in (1, 2, 4, 8)] for z in SEEDS])
            print(f"  {name}: rounds 1/2/4/8 " + " ".join(f"{v:.2f}" for v in R.mean(0)) + " | 8 rounds per seed " + " ".join(f"{v:.2f}" for v in R[:, 3]), flush=True)
    R = [recall(20, z, 1, 0, True, (150,))[8, 150] for z in SEEDS]
    print(f"whole code, noise 150 (§126), 20 facts: {np.mean(R):.2f} | per seed " + " ".join(f"{v:.2f}" for v in R))
