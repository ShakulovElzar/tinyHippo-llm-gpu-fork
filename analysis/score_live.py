#!/usr/bin/env python3
"""WORKLOG 108, 113: ask the live memory backend every question alone, in its own process run, on a finished night. Usage: score_live.py SEED [1|12] [NIGHT, default as below]
1: a §105 night at 1%; 12: a night of 10 facts at 12% (slim copy, default out/em/p115_f10_sSEED_l.h5 with the true 12% DG; §113 used p104_f10_s%d_l.h5 and DG 1%). Prints recall@1 with the learned weights (M) and without learning (N, same
input), the AUC of the best score (questions against off-topic), seconds; at 12% also every best score, for the threshold of "do not remember"."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from llm.backends import TinyHippoLiveBackend
from score_t4 import auc
s, scale = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1; em = ROOT / "out/em"
mem_path, name, night = {1: (ROOT / "llm/bench/mem_pairs10.json", "p105_{}_s%d.json", "p105_s%d.h5"), 12: (ROOT / "out/nous/mem10.json", "p91_{}_f10_s%d.json", "p115_f10_s%d_l.h5")}[scale]
night = sys.argv[3] if len(sys.argv) > 3 else night
probes = json.load(open(em / (name.format("probes") % s)))
mem = sorted(json.load(open(mem_path))["memories"], key=lambda m: m["slot"])
b = TinyHippoLiveBackend(workdir=ROOT / f"out/llm_live/{night % s}_live", seed=s, arms="M:4,N:4", scale=scale)
for m in mem: b.remember(str(m["id"]), m["text"])
b.load([str(em / (night % s))], b.night_flags(80, mem_path, em / (name.format("codes") % s)))
lab, sec, M, N = np.array(probes["labels"]), [], [], []
for q in probes["text"]:
    t = time.perf_counter(); b.recall(q, 1); sec.append(time.perf_counter() - t)
    a, ref = (b.workdir / f"{x}_answer.h5" for x in ("question", "reference1")); M.append([b.scores(a, ref)[p] for p in range(10)]); N.append([b.scores(a, ref, "N")[p] for p in range(10)])
M, N, on = np.array(M), np.array(N), lab >= 0; best, right = M.max(1), M.argmax(1) == lab
print(f"seed {s}: recall@1 M {np.mean(right[on]):.3f} N {np.mean(N.argmax(1)[on] == lab[on]):.3f} | off-topic AUC M {auc(best[on], best[~on]):.2f}"
      f" | seconds per question: median {np.median(sec):.1f}, max {max(sec):.1f} | {on.sum()} questions, {(~on).sum()} off-topic", flush=True)
if scale == 12:
    thr = max(sorted(best), key=lambda t: np.mean((best >= t)[on] & right[on]) - np.mean(best[~on] >= t))
    json.dump({"best": best.tolist(), "right": right.tolist(), "on": on.tolist()}, open(em / f"{night % s}_live.json", "w"))
    print(f"  best threshold on this seed {thr:.4f}: right {np.mean((best >= thr)[on] & right[on]):.2f}, off-topic answered {np.mean(best[~on] >= thr):.2f}", flush=True)
