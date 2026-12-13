#!/usr/bin/env python3
"""WORKLOG 108: ask the live memory backend every question alone, in its own process run, on a finished §105 night. Usage: score_live.py SEED
Prints one line: recall@1 with the learned weights (M) and without learning (N, same input), best score on questions and off-topic, seconds."""
import json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from llm.backends import TinyHippoLiveBackend
from score_t4 import auc
s = int(sys.argv[1]); em = ROOT / "out/em"
probes = json.load(open(em / f"p105_probes_s{s}.json")); n = len(probes["text"])
mem_path = ROOT / "llm/bench/mem_pairs10.json"; mem = sorted(json.load(open(mem_path))["memories"], key=lambda m: m["slot"])
b = TinyHippoLiveBackend(workdir=ROOT / f"out/llm_live/p108_s{s}", seed=s, arms="M:4,N:4")
for m in mem: b.remember(m["id"], m["text"])
b.load([str(em / f"p105_s{s}.h5")], b.night_flags(80, mem_path, em / f"p105_codes_s{s}.json"))
lab, sec, M, N = np.array(probes["labels"]), [], [], []
for q in probes["text"]:
    t = time.perf_counter(); b.recall(q, 1); sec.append(time.perf_counter() - t)
    a, ref = (b.workdir / f"{x}_answer.h5" for x in ("question", "reference1")); M.append([b.scores(a, ref)[p] for p in range(10)]); N.append([b.scores(a, ref, "N")[p] for p in range(10)])
M, N, on = np.array(M), np.array(N), lab >= 0
print(f"seed {s}: recall@1 M {np.mean(M.argmax(1)[on] == lab[on]):.3f} N {np.mean(N.argmax(1)[on] == lab[on]):.3f} | off-topic AUC M {auc(M.max(1)[on], M.max(1)[~on]):.2f}"
      f" | seconds per question: median {np.median(sec):.1f}, max {max(sec):.1f} | {on.sum()} questions, {(~on).sum()} off-topic", flush=True)
