#!/usr/bin/env python3
"""WORKLOG 131 B, exploratory: does the non-spiking twin (§129: an event wakes 19% of the fact's cells and 2.6% of the others, noise 35) show the same two facts of 118 B,
one that gains from more replays and one that does not? If yes, the cause is in the text codes and the schedule. Usage (repository root): twin_importance.py"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from twin_test import onehot, NE, NL, K, ETA
from llm.backends.tinyhippo import replay_order


def night(X, order, seed, own=.19, leak=.026, fixed=False, taught=0):
    """learned weights, wiring, EC LV patterns. `taught` draws other sleep events on the same wiring"""
    r = np.random.default_rng(seed); T = (r.random((len(X), NL)) < .3).astype(np.float32); pre = r.integers(0, NE, (NL, K)); w = np.ones((NL, K), np.float32); r = np.random.default_rng((seed, taught))
    event = lambda p: (r.random(NE) < np.where(X[p] > 0, own, leak)).astype(np.float32); fix = [event(p) for p in range(len(X))]; mx = None
    for p in order:
        x = fix[p] if fixed else event(p)
        if mx is None: mx, my = x.copy(), T[p].copy()
        ex, ey = x - mx, T[p] - my; w = np.clip(w + ETA * (ex - ex.mean())[pre] * (ey - ey.mean())[:, None], .1, 1.9); mx += .1 * ex; my += .1 * ey
    return w, pre, T


def ask(net, Q, base, lab, noise=35, rep=8, seed=0):
    """(margin per question, hits per question) with one baseline = the mean answer to off-topic questions"""
    w, pre, T = net; g = np.random.default_rng(seed); f = lambda Z: np.stack([(w * z[pre]).sum(1) for z in Z]); D0, B = f(Q), f(base).mean(0); Tc = T - T.mean(0); Tc -= Tc.mean(1, keepdims=True); Tc /= np.linalg.norm(Tc, axis=1, keepdims=True)
    unit = lambda V: (lambda C: C / np.linalg.norm(C, axis=1, keepdims=True))(V - V.mean(1, keepdims=True)); i = np.arange(len(lab)); H = np.zeros(len(lab)); M = np.zeros(len(lab))
    for _ in range(20):
        s = unit(D0 - B + noise / np.sqrt(rep) * g.standard_normal(D0.shape)) @ Tc.T; own = s[i, lab]; M += (own - (s.sum(1) - own) / (len(T) - 1)) / 20; H += (s.argmax(1) == lab) / 20
    return M, H


if __name__ == "__main__":
    R = {}
    for s in (2222, 2323, 2424, 2525):
        told = np.random.default_rng(s).permutation(10); a, b = np.argsort(told)[:2]; d = ROOT / f"out/llm_live/importance12_s{s}"
        X = onehot(json.loads((d / "night1_codes_by_place.json").read_text())); C = json.loads((d / "baseline_cues.json").read_text()); Q, lab, base = onehot(C["codes"][:22]), np.array(C["labels"][:22]), onehot(C["codes"][22:])
        real = [v[2] for v in json.loads((d / "state.json").read_text())["places"]]; alone = lambda p: [.95 if q == p else .5 for q in range(10)]
        for fixed in (False, True):
            for k in range(3):
                res = {n: ask(night(X, replay_order(v, 2), s, fixed=fixed, taught=k), Q, base, lab) for n, v in (("equal", [.5] * 10), ("both", real), ("allergy only", alone(a)), ("son only", alone(b)))}
                for n in ("both", "allergy only", "son only"):
                    for f, p in (("allergy", a), ("son", b)): R.setdefault((fixed, n, f, s), []).append([np.mean(res[n][j][lab == p]) - np.mean(res["equal"][j][lab == p]) for j in (0, 1)])
    for fixed in (False, True):
        for n in ("both", "allergy only", "son only"):
            for f in ("allergy", "son"):
                v = np.array([np.mean(R[fixed, n, f, s], 0) for s in (2222, 2323, 2424, 2525)]); print(f"{'fixed' if fixed else 'fresh'} cells, more replays for {n}: {f} margin change per seed {' '.join(f'{x:+.3f}' for x in v[:, 0])}, mean {v[:, 0].mean():+.3f} | hits {v[:, 1].mean():+.2f}", flush=True)
