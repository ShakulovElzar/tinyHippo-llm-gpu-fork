#!/usr/bin/env python3
"""WORKLOG 130, part A: what the DG does with a fact. Usage: dg_role.py RUN.h5 ... (runs with --ec-codes and DG spikes)
Per run: decoding of the fact (leave one out, chance 1/F) in the DG granule cells and EC LII; active share of granule cells per block.
Offline, from the codes alone: random wiring EC LII -> DG (K 50) and the 3% most driven cells fire; the overlap of two facts' cells
(Jaccard) at the input and in that DG, for the pairs of similar facts (0-1, 2-3, ...) and for all other pairs."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
from decode_identity import loo_acc
jac = lambda A, B: (A & B).sum() / (A | B).sum()
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]
        Z = {k: counts(f, k, (0, 120))[:U] for k in ("ec_lii", "dg_gc")}; codes = [f[f"ec_codes/{p}"][:] for p in range(P)]
    G = Z["dg_gc"]
    own = np.mean([np.corrcoef(G[y == p])[np.triu_indices((y == p).sum(), 1)].mean() for p in range(P)]); M = np.stack([G[y == p].mean(0) for p in range(P)])
    print(f"{os.path.basename(path)} F {P}: decoding EC LII {loo_acc(Z['ec_lii'], y, P):.2f}, DG {loo_acc(G, y, P):.2f} (chance {1 / P:.2f}) | DG active per block {(G > 0).mean():.3f}, r of two blocks of one fact {own:.3f}", end="")
    N = Z["ec_lii"].shape[1]; X = np.zeros((P, N), bool)
    for p, c in enumerate(codes): X[p, c] = True
    r = np.random.default_rng(0); D = X[:, r.integers(0, N, (12000, 50))].sum(2) + 1e-6 * r.random((P, 12000)); A = D >= np.quantile(D, .97, axis=1, keepdims=True)
    pr = [(p, q) for p in range(P) for q in range(p + 1, P)]; sim = [(p, q) for p, q in pr if p // 2 == q // 2]
    for n, s in (("similar pairs", sim), ("other pairs", [v for v in pr if v not in sim])):
        print(f" | {n}: overlap EC LII {np.mean([jac(X[a], X[b]) for a, b in s]):.2f} -> offline DG {np.mean([jac(A[a], A[b]) for a, b in s]):.2f}", end="")
    print()
