#!/usr/bin/env python3
"""WORKLOG 131 A, exploratory: is the effect of importance in the nights of 118 B and only the yes/no count of 6 questions too coarse, or is it not there?
margin = (score of the right fact) - (mean score of the other nine), a graded measure from recorded answers; 114 (where importance passed) is the positive control.
Baseline of an answer: the mean of all off-topic answers, or of the questions themselves. `linear`: the question code through w - 1, no spikes (118 only).
Usage (repository root): importance_margin.py"""
import ast, json, sys
from pathlib import Path
import h5py, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis"))
from score_reinstate import counts, unit
from score_p114 import signflip
src = (ROOT / "llm/bench/live_importance.py").read_text(); i = src.index("SAY = ") + 6; SAY = ast.literal_eval(src[i:src.index("]\nseed") + 1])


def read(T, Q, base, lab, crit):
    """(margin critical, margin others, hits critical, hits others), mean over the questions"""
    s = unit(Q - base) @ unit(T - T.mean(0)).T; own = s[np.arange(len(lab)), lab]; m = own - (s.sum(1) - own) / 9; ok = s.argmax(1) == lab; c = np.isin(lab, crit)
    return np.array([m[c].mean(), m[~c].mean(), ok[c].mean(), ok[~c].mean()])


def night(answer):
    with h5py.File(answer) as f:
        U = int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]; arm = f["lii_lv/arm_of_epoch"][:]; pr = f["ec_cue_codes/probe_of_epoch"][:]
        A, B = counts(f, "ec_lv", (30, 50))[:U], counts(f, "ec_lv", (0, 120)); lab = f["ec_cue_codes/label"][:]
    T = np.stack([A[y == p].mean(0) for p in range(10)]); te = (np.arange(len(pr)) >= U) & (arm == 0) & (pr >= 0)
    return T, B[te], lab[pr[te]], pr[te]


def linear(h5, codes, T):
    with h5py.File(h5) as f:
        a = f["lii_lv/pre_gid"][:].astype(int) - int(f["ec_lii"].attrs["gid_first"]); b = f["lii_lv/post_gid"][:].astype(int) - int(f["ec_lv"].attrs["gid_first"]); d = f["lii_lv/w_M"][:].astype(float) - 1
        n = int(f["ec_lii"].attrs["n_cells"])
    out = []
    for c in codes:
        x = np.zeros(n); x[c] = 1; out.append(np.bincount(b, d * x[a], T.shape[1]))
    return np.array(out)


def facts(T, Q, base, lab):
    """margin per fact"""
    s = unit(Q - base) @ unit(T - T.mean(0)).T; own = s[np.arange(len(lab)), lab]; m = own - (s.sum(1) - own) / 9
    return np.array([m[lab == p].mean() for p in range(10)])


def overlap(codes, stored, lab):
    """share of the question's cells that are in the code of its own fact, and of the best other fact"""
    o = np.array([[len(set(c) & set(f)) / len(c) for f in stored] for c in codes]); own = o[np.arange(len(lab)), lab]; o[np.arange(len(lab)), lab] = 0
    return own.mean(), o.max(1).mean()


def show(name, D):
    D = np.array(D); d = D[:, 1] - D[:, 0]
    for k, n in enumerate(("margin critical", "margin others", "hits critical", "hits others")):
        print(f"{name} | {n}: equal {D[:, 0, k].mean():+.3f} -> importance {D[:, 1, k].mean():+.3f}, change per seed {' '.join(f'{v:+.3f}' for v in d[:, k])} | mean {d[:, k].mean():+.3f}, above 0 on {(d[:, k] > 0).sum()}/{len(d)}, p {signflip(d[:, k]):.4f}")


sets = {l.split()[0]: [int(v) for v in l.split()[1].split(",")] for l in open(ROOT / "out/em/p114_sets.txt")}
S = [2222, 2323, 2424, 2525, 2626, 2727, 2828, 2929]; G, C = [], []
for s in S:
    g, c = [], []
    for k in ("22", "61"):
        T, Q, lab, pr = night(ROOT / f"out/em/p114_r{k}_s{s}_q.h5"); on = lab >= 0
        g.append(read(T, Q[on], Q[~on].mean(0), lab[on], sets[str(s)])); c.append(read(T, Q[on], Q[on].mean(0), lab[on], sets[str(s)]))
    G.append(g); C.append(c)
show("114, off-topic baseline", G); show("114, questions centred", C)
S = [2222, 2323, 2424, 2525]; G, C, L = [], [], []
for s in S:
    g, c, l = [], [], []; told = np.random.default_rng(s).permutation(len(SAY)); crit = [p for p, k in enumerate(told) if k < 2]
    for k in ("equal", "importance"):
        d = ROOT / f"out/llm_live/{k}12_s{s}"; T, Q, lab, pr = night(d / "baseline_answer.h5"); n = int((json.loads((d / "baseline_cues.json").read_text())["labels"].index(-1)))
        Q = Q.reshape(-1, n + 24, Q.shape[1]).mean(0); lab = lab[:n + 24]; on = lab >= 0
        g.append(read(T, Q[on], Q[~on].mean(0), lab[on], crit)); c.append(read(T, Q[on], Q[on].mean(0), lab[on], crit))
        codes = json.loads((d / "baseline_cues.json").read_text())["codes"]; q = linear(d / "learned1.h5", codes, T); l.append(read(T, q[on], q[~on].mean(0), lab[on], crit))
    G.append(g); C.append(c); L.append(l)
show("118, off-topic baseline", G); show("118, questions centred", C); show("118, linear, no spikes", L)

print("change of the margin per important fact (off-topic baseline) | question cells in the own code, in the best other code | overlap of the two important facts")
pair = lambda F, c: len(set(F[c[0]]) & set(F[c[1]])) / len(F[c[0]])
for s in (2222, 2323, 2424, 2525, 2626, 2727, 2828, 2929):
    F = json.load(open(ROOT / f"out/em/p91_codes_f10_s{s}.json")); C = json.load(open(ROOT / f"out/em/p91_probes_f10_s{s}.json")); I = sets[str(s)]; M = []
    for k in ("22", "61"):
        T, Q, lab, _ = night(ROOT / f"out/em/p114_r{k}_s{s}_q.h5"); on = lab >= 0; M.append(facts(T, Q[on], Q[~on].mean(0), lab[on]))
    j = [i for i, l in enumerate(C["labels"]) if l in I]; print(f"114 {s}: {' '.join(f'fact {p} {(M[1] - M[0])[p]:+.3f}' for p in I)} | {'%.2f, %.2f' % overlap([C['codes'][i] for i in j], F, np.array(C['labels'])[j])} | {pair(F, I):.2f}")
for s in (2222, 2323, 2424, 2525):
    told = np.random.default_rng(s).permutation(10); I = list(np.argsort(told)[:2]); M = []
    for k in ("equal", "importance"):
        d = ROOT / f"out/llm_live/{k}12_s{s}"; T, Q, lab, _ = night(d / "baseline_answer.h5"); Q = Q.reshape(-1, 46, Q.shape[1]).mean(0); M.append(facts(T, Q[:22], Q[22:].mean(0), lab[:22]))
    F = json.loads((d / "night1_codes_by_place.json").read_text()); C = json.loads((d / "baseline_cues.json").read_text()); j = [i for i in range(22) if C["labels"][i] in I]
    print(f"118 {s}: allergy {(M[1] - M[0])[I[0]]:+.3f} son {(M[1] - M[0])[I[1]]:+.3f} | {'%.2f, %.2f' % overlap([C['codes'][i] for i in j], F, np.array(C['labels'])[j])} | {pair(F, I):.2f}")
