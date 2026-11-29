#!/usr/bin/env python3
"""How large is the learned CA1 -> EC LV pattern contrast, against the input it can use? (WORKLOG §55)

    score_contrast.py RUN.h5 [RUN2.h5 ...]      (runs with stc_lv: --stc-ec-lv)

Per EC LV cell: summed CA1 input weight from each CA1 pattern (home group mod P).
The cell's preferred pattern is the one with the largest mean dw.
  weight contrast = mean over cells of (own - mean other) / mean over patterns,
                    before (w_init) and after (w_final) learning;
  mean w          = mean synaptic weight before -> after (non-specific growth);
  CA1 contrast    = in each pattern's blocks, (home CA1 cells - other CA1 cells) / all,
                    spike counts in the SWR windows: the input contrast a rule can use;
  recall          = mean diagonal of the LOO decoder table (llm/backends/tinyhippo.py)
                    on EC LV and mPFC, chance 1/P.
"""
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import decode_identity as D  # noqa: E402
from llm.backends.tinyhippo import decode_table  # noqa: E402


def score(path):
    f = h5py.File(path, "r")
    P, nb, ep = int(f.attrs["n_patterns"]), int(f.attrs["n_epochs"]), float(f.attrs["epoch_ms"])
    G = f["ca3_sup/group_ids"].shape[0]
    c1 = f["ca1_pyr"]
    n1, g1 = int(c1.attrs["n_cells"]), int(c1.attrs["gid_first"])
    pat1 = (c1["home_group"][:] if "home_group" in c1 else np.arange(n1) % G) % P
    lv = f["ec_lv"]
    nlv, glv = int(lv.attrs["n_cells"]), int(lv.attrs["gid_first"])
    s = f["stc_lv"]
    w0, w1 = s["w_init"][:], s["w_final"][:]
    pre, post = s["pre_gid"][:] - g1, s["post_gid"][:] - glv
    pp = pat1[pre]

    def summed(w):
        S = np.zeros((nlv, P))
        np.add.at(S, (post, pp), w)
        return S

    C = np.zeros((nlv, P))
    np.add.at(C, (post, pp), 1)
    S0, S1 = summed(w0), summed(w1)
    pref = np.argmax((S1 - S0) / np.maximum(C, 1), 1)
    cells = np.arange(nlv)

    def contrast(S):
        own = S[cells, pref]
        other = (S.sum(1) - own) / (P - 1)
        return float(np.mean((own - other) / S.mean(1)))

    y = np.asarray(D.schedule(f, nb, P))
    X, _ = D.binned(c1["spk_times"][:], c1["spk_senders"][:], g1, n1, nb, ep)
    R = np.stack([X.sum(2)[y == q].mean(0) for q in range(P)])
    act = float(np.mean([(R[q, pat1 == q].mean() - R[q, pat1 != q].mean()) / R[q].mean()
                         for q in range(P)]))
    rec = {st: float(np.trace(decode_table(path, st)) / P) for st in ("ec_lv", "mpfc")}
    print(f"{path}: inputs/cell {C.sum(1).mean():.0f}  weight contrast {contrast(S0):+.3f} -> "
          f"{contrast(S1):+.3f}  mean w {w0.mean():.3f} -> {w1.mean():.3f}  CA1 contrast {act:+.3f}  "
          f"recall EC LV {rec['ec_lv']:.2f} mPFC {rec['mpfc']:.2f} (chance {1 / P:.2f})")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        score(p)
