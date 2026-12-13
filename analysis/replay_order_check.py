#!/usr/bin/env python3
"""WORKLOG 118 B, after the result: does the ORDER of the replays matter? The recorded events of an importance night are learned again in other orders (the synapses are
silent in sleep, so only the order changes) and the questions are asked on the cortex alone. A real night in another order would give other spikes; this is an estimate.
Usage (repository root): replay_order_check.py SEED ...   prints recall of the 2 critical and the 8 other facts for the order of the night and for random orders"""
import ast, json, shutil, subprocess, sys
from pathlib import Path
import h5py, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from llm.backends import TinyHippoLiveBackend as B
from score_reinstate import counts, unit

src = (ROOT / "llm/bench/live_importance.py").read_text(); i = src.index("SAY = ") + 6; SAY = ast.literal_eval(src[i:src.index("]\nseed") + 1])


def learn(f, order):
    g = f["lii_lv"]; X, Y = counts(f, "ec_lii", tuple(g.attrs["win_pre"]))[order], counts(f, "ec_lv", tuple(g.attrs["win_post"]))[order]
    i, j = g["pre_gid"][:].astype(int) - int(f["ec_lii"].attrs["gid_first"]), g["post_gid"][:].astype(int) - int(f["ec_lv"].attrs["gid_first"])
    w, mx, my = np.ones(len(i)), X[0].copy(), Y[0].copy()
    for x, y in zip(X, Y):
        ex, ey = x - mx, y - my
        w = np.clip(w + 0.1 * (ex - ex.mean())[i] * (ey - ey.mean())[j], 0.1, 1.9); mx += 0.1 * (x - mx); my += 0.1 * (y - my)
    return w


for seed in map(int, sys.argv[1:]):
    d = ROOT / f"out/llm_live/importance12_s{seed}"; b = B(workdir=d, seed=seed, scale=12, resume=True); told = np.random.default_rng(seed).permutation(len(SAY))
    q = [(p, t) for p, k in enumerate(told) for t in SAY[k][1]]; texts = [t for _, t in q] + list(B.REFERENCE); lab = np.array([p for p, _ in q] + [-1] * len(B.REFERENCE))
    cue = d / "order_cues.json"; cue.write_text(json.dumps({"codes": b._codes(texts, "order"), "labels": lab.tolist()}))
    night, crit = d / "learned1.h5", [p for p, k in enumerate(told) if k < 2]
    with h5py.File(night) as f:
        U = int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]; A = counts(f, "ec_lv", (30, 50))[:U]
        assert np.abs(learn(f, np.arange(U)) - f["lii_lv/w_M"][:]).max() < 1e-3
        T = np.stack([A[y == p].mean(0) for p in range(10)]); W = {"night": learn(f, np.arange(U)), **{f"random {r}": learn(f, np.random.default_rng(r).permutation(U)) for r in range(3)}}
    for name, w in W.items():
        h, out = d / "order_learned.h5", d / "order_answer.h5"; shutil.copy(night, h)
        with h5py.File(h, "a") as f: f["lii_lv/w_M"][...] = w
        subprocess.run([sys.executable, "cortex_probe.py", str(h), str(out), "--repeats", "4", *b.brain["flags"], "--ec-cue-codes", str(cue)], cwd=ROOT, check=True, capture_output=True)
        with h5py.File(out) as f: R = counts(f, "ec_lv", (0, 120))[U:].reshape(4, len(lab), -1).mean(0)
        s = unit(R[lab >= 0] - R[lab < 0].mean(0)) @ unit(T - T.mean(0)).T; ok = s.argmax(1) == lab[lab >= 0]; l = lab[lab >= 0]
        per = np.array([ok[l == p].mean() for p in range(10)]); c = np.isin(np.arange(10), crit)
        print(f"seed {seed}, order {name}: 2 critical {per[c].mean():.2f}, 8 others {per[~c].mean():.2f} | margin of the critical questions {np.mean([s[k, l[k]] - np.delete(s[k], l[k]).max() for k in np.flatnonzero(np.isin(l, crit))]):+.3f}", flush=True)
