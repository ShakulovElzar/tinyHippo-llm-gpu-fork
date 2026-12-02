#!/usr/bin/env python3
"""§67 scorer: does an EC LII cue, after the cut, reinstate the pattern the hippocampus evoked in EC LV? RUN.h5 [...]

Template per pattern = mean EC LV count 30-50 ms after the event start in the blocks between --lii-lv-learn-until and
--lesion-at (CA1 intact, direct path silent, not used for learning), minus the mean over patterns.
Test vector = EC LV count 0-120 ms after the event start of a cue block, minus the mean over the blocks of the same arm
and cue fraction. Match = pattern with the highest correlation over cells. Arms: M learned, N no learning, S wrong
teacher (pattern p learned the response to p - 1). Per run: accuracy on f 0.5 + 0.25 pooled and on f 0, for the true
label and (S) the shifted label; validity numbers. Over runs: M - N, M - S, bootstrap 95% CI, exact one-sided sign-flip p.
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_identity import loo_acc  # noqa: E402
from recall_thin import signflip  # noqa: E402


def counts(f, key, win):
    g, ep_ms, nb = f[key], float(f.attrs["epoch_ms"]), int(f.attrs["n_epochs"])
    t0, n = float(f.attrs["swr_fwd_start"]), int(g.attrs["n_cells"])
    t, s = g["spk_times"][:].astype(float), g["spk_senders"][:].astype(np.int64) - int(g.attrs["gid_first"])
    ep = np.floor(t / ep_ms).astype(int)
    rel = t - ep * ep_ms - t0
    m = (rel >= win[0]) & (rel < win[1]) & (ep < nb) & (s >= 0) & (s < n)
    return np.bincount(ep[m] * n + s[m], minlength=nb * n).reshape(nb, n).astype(float)


def sleep_rho(path, U, y, P):
    """§68: Spearman rho per sleep block, CA3 SUP, the block's pattern groups in drive order, forward event window."""
    from scipy.stats import spearmanr
    with h5py.File(path) as f:
        if "ca3_sup" not in f:
            return np.full(U, np.nan)
        g, ep_ms, G = f["ca3_sup"], float(f.attrs["epoch_ms"]), int(f.attrs["n_groups"])
        w0, w1 = float(f.attrs["swr_fwd_start"]), float(f.attrs["swr_fwd_stop"])
        n = int(g.attrs["n_cells"])
        t, s = g["spk_times"][:].astype(float), g["spk_senders"][:].astype(np.int64) - int(g.attrs["gid_first"])
    grp = np.minimum(s // (n // G), G - 1)
    ep = np.floor(t / ep_ms).astype(int)
    rel = t - ep * ep_ms
    out = []
    for b in range(U):
        groups = list(range(y[b], G, P))
        m = (ep == b) & (rel >= w0) & (rel <= w1)
        mt = [(k, t[m][grp[m] == gg].mean()) for k, gg in enumerate(groups) if np.any(grp[m] == gg)]
        out.append(spearmanr(*zip(*mt))[0] if len(mt) >= 3 else np.nan)
    return np.array(out)


def unit(X):
    X = X - X.mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def match(X, T):
    return unit(X - X.mean(0)) @ unit(T - T.mean(0)).T


def run(path, key="ec_lv", tmpl_win=(30, 50), verbose=True):
    with h5py.File(path) as f:
        a = f["lii_lv"].attrs
        L, U, W = int(a["lesion_at"]), int(a["learn_until"]), a["arms"].split(",")
        sleep = int(a.get("sleep_until", 0)) > 0   # §68: learning blocks are sleep, EC LII is driven only in [U, L)
        y, P = np.asarray(f.attrs["epoch_pattern"]), int(f.attrs["n_patterns"])
        arm, frac = f["lii_lv/arm_of_epoch"][:], f["cue/frac"][:]
        A, B = counts(f, key, tmpl_win), counts(f, key, (0, 120))
        E = counts(f, "ec_lii", (0, 120))
        hz = counts(f, "ec_lv", (0, 120)).mean(1) / 0.12
    tm = np.arange(U, L)
    T = np.stack([A[tm][y[tm] == p].mean(0) for p in range(P)])
    teacher = loo_acc(A[:L], y[:L], P)
    out = dict(teacher=teacher)
    ref = tm if sleep else np.arange(U)
    EC = np.stack([E[ref][y[ref] == p].mean(0) for p in range(P)])
    if sleep:   # descriptive: teacher in sleep, EC LII reinstated by the sleep events
        out["sleep_teacher"] = loo_acc(A[:U], y[:U], P)
        out["sleep_ec_lii"] = float(np.mean((unit(E[:U] - E[:U].mean(0)) @ unit(EC - EC.mean(0)).T).argmax(1) == y[:U]))
        out["sleep_rho"] = sleep_rho(path, U, y, P)
    te = np.flatnonzero((np.arange(len(y)) >= L) & (frac == 0.5))
    out["ec_lii"] = float(np.mean((unit(E[te]) @ unit(EC - EC.mean(0)).T).argmax(1) == y[te])) if len(te) else np.nan
    for k, w in enumerate(W):
        n, hit, shift, zero = w.split(":")[0], [], [], []
        for fr in sorted(set(frac[L:]), reverse=True):
            te = np.flatnonzero((np.arange(len(y)) >= L) & (arm == k) & (frac == fr))
            pr = match(B[te], T).argmax(1)
            (hit if fr > 0 else zero).extend(pr == y[te])
            if fr > 0:
                shift.extend(pr == (y[te] - 1) % P)
            if verbose and key == "ec_lv" and fr == 0.5:
                out[f"{w} Hz f0.5"] = hz[te].mean()
        out[w] = dict(arm=n, acc=float(np.mean(hit)), shift=float(np.mean(shift)), f0=float(np.mean(zero)) if zero else np.nan)
    return out


if __name__ == "__main__":
    res = []
    for p in sys.argv[1:]:
        r = run(p)
        res.append(r)
        if "sleep_rho" in r:
            print(f"    sleep (descriptive): teacher LOO {r['sleep_teacher']:.2f}  EC LII reinstated {r['sleep_ec_lii']:.2f}  "
                  f"CA3 rho median {np.nanmedian(r['sleep_rho']):+.2f}, >= 0.5 in {np.sum(r['sleep_rho'] >= 0.5)}/{len(r['sleep_rho'])}")
        print(f"{os.path.basename(p)}: teacher LOO {r['teacher']:.2f}  EC LII cue decode {r['ec_lii']:.2f}  " + "  ".join(
            f"{w}: {v['acc']:.2f} (shifted {v['shift']:.2f}, f0 {v['f0']:.2f}, {r[w + ' Hz f0.5']:.1f} Hz)"
            for w, v in r.items() if isinstance(v, dict)), flush=True)
        if len(sys.argv) < 12:
            m = run(p, "mpfc", (40, 70), False)
            print("    mPFC (descriptive): " + "  ".join(f"{w} {v['acc']:.2f}" for w, v in m.items() if isinstance(v, dict)), flush=True)
    if len(res) > 1:
        get = lambda a: np.array([[v for v in r.values() if isinstance(v, dict) and v["arm"] == a][0]["acc"] for r in res])
        rng = np.random.default_rng(0)
        for a in "NS":
            d = get("M") - get(a)
            lo, hi = np.percentile(rng.choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
            print(f"M - {a}: mean {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], positive {(d > 0).sum()}/{len(d)}, sign-flip p {signflip(d):.4f}")
