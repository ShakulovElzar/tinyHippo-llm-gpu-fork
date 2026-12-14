#!/usr/bin/env python3
"""WORKLOG 126: the non-spiking twin of §125 (noise 150, frozen) on the tests of §119: importance, similar facts, forgetting.
Usage (repository root): twin_test.py DIR SEED ...   DIR holds the codes, questions and sets files of the GPU runs."""
import json, subprocess, sys
from itertools import product
import numpy as np
NE, NL, K, ETA, NOISE, REP = 12005, 7203, 200, .1, 150, 4


def onehot(codes):
    X = np.zeros((len(codes), NE), np.float32)
    for a, c in enumerate(codes): X[a, c] = 1
    return X


def twin(codes, probes, sched, seed, stops):
    """{number of events: (answers, labels)}: learn along the schedule as relearn.py does, ask all questions after the given numbers of events"""
    r = np.random.default_rng(seed); q = json.load(open(probes)); l = np.array(q["labels"]); Q = onehot(q["codes"])[l >= 0]; l = l[l >= 0]
    X = onehot(json.load(open(codes))); T = (r.random((len(X), NL)) < .3).astype(np.float32); pre = r.integers(0, NE, (NL, K)); w = np.ones((NL, K), np.float32)
    mx, my, out = X[sched[0]].copy(), T[sched[0]].copy(), {}; Tc = T - T.mean(0); Tc -= Tc.mean(1, keepdims=True)
    for n in range(len(sched) + 1):
        if n in stops:
            D = np.stack([(w * x[pre]).sum(1) for x in Q]); D = np.tile(D, (REP, 1)); D = D + NOISE * r.standard_normal(D.shape)
            D -= D.mean(0); D -= D.mean(1, keepdims=True); out[n] = ((D @ Tc.T) / np.linalg.norm(Tc, axis=1)).argmax(1), np.tile(l, REP)
        if n < len(sched):
            ex, ey = X[sched[n]] - mx, T[sched[n]] - my
            w = np.clip(w + ETA * (ex - ex.mean())[pre] * (ey - ey.mean())[:, None], .1, 1.9); mx += .1 * (X[sched[n]] - mx); my += .1 * (T[sched[n]] - my)
    return out


def sched(script, *a): return [int(v) for v in subprocess.check_output([sys.executable, f"out/em/{script}", *map(str, a)], text=True).split(",")]
def sets(d, name, s): return next([[int(v) for v in x.split(",")] for x in l.split()[1:]] for l in open(f"{d}/{name}") if l.split()[0] == str(s))
def per_fact(al, facts): a, l = al; return np.mean([np.mean(a[l == p] == p) for p in facts])
def share(al): a, l = al; own, par = np.mean(a == l), np.mean(a == l // 2 * 2 + 1 - l % 2); return own, par, own / max(own + par, 1e-9)
def sf(x): return np.mean([abs((x * np.array(s)).mean()) >= abs(x.mean()) - 1e-12 for s in product([1, -1], repeat=len(x))])


if __name__ == "__main__":
    d, E = sys.argv[1], {"importance: important, uneven - equal": [], "importance: others, uneven - equal": [], "similar facts: share M - 0.5": [], "similar facts: share M - 1 round": [], "forgetting: effect": []}
    for s in sys.argv[2:]:
        c, q = f"{d}/p91_codes_f10_s{s}.json", f"{d}/p91_probes_f10_s{s}.json"; I, O = sets(d, "p114_sets.txt", s); A1, A2, B = sets(d, "p110_sets.txt", s)
        e, u = (twin(c, q, sched("p114_sched.py", s, *v), int(s), {20})[20] for v in ((2, 2), (6, 1)))
        i0, i1, o0, o1 = per_fact(e, I), per_fact(u, I), per_fact(e, O), per_fact(u, O)
        g = twin(f"{d}/p111_codes_s{s}.json", f"{d}/p111_probes_s{s}.json", [p for _ in range(8) for p in range(10)], int(s), {10, 80}); h1, h8 = share(g[10]), share(g[80])
        t = twin(c, q, sched("p103_sched.py", s, 5, 20), int(s), {30, 170}); w = [[np.mean((a == l)[np.isin(l, x)]) for a, l in (t[30], t[170])] for x in (A1, A2, B)]
        for k, v in zip(E, (i1 - i0, o1 - o0, h8[2] - .5, h8[2] - h1[2], (w[0][1] - w[0][0]) - (w[1][1] - w[1][0]))): E[k].append(v)
        print(f"{s}: important {i0:.2f} -> {i1:.2f}, others {o0:.2f} -> {o1:.2f} | pairs own {h8[0]:.2f} partner {h8[1]:.2f} share {h1[2]:.2f} -> {h8[2]:.2f} | "
              f"A1 {w[0][0]:.2f} -> {w[0][1]:.2f}, A2 {w[1][0]:.2f} -> {w[1][1]:.2f}, B {w[2][0]:.2f} -> {w[2][1]:.2f}", flush=True)
    for k, v in E.items(): v = np.array(v); print(f"{k}: {v.mean():+.3f}, positive {np.sum(v > 0)}/{len(v)}, sign-flip p {sf(v):.4f}")
