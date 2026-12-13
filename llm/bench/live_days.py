"""WORKLOG 116: two days of the live memory. Day 1: five facts, a night; day 2: five more facts, a night that goes on from the first. Every question goes into
the model alone. With SCALE 12 the backend itself starts each night on the GPU (llm/gpu_night.py). usage: python llm/bench/live_days.py SEED [SCALE=12] [ROUNDS=8]"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from llm.backends import TinyHippoLiveBackend
from score_t4 import auc

seed, scale, rounds = (int(a) for a in (sys.argv[1:] + ["12", "8"][len(sys.argv) - 2:]))
facts = sorted(json.load(open(ROOT / "llm/bench/mem_t6_10.json"))["memories"], key=lambda m: m["slot"])
Q = json.load(open(ROOT / "llm/bench/t6_questions20.json"))
night = {"night_cmd": (sys.executable, "llm/gpu_night.py")} if scale == 12 else {}
b = TinyHippoLiveBackend(workdir=ROOT / f"out/llm_live/days{scale}_s{seed}", seed=seed, arms="M:4,N:4", scale=scale, **night)
best = lambda s: max(s, key=s.get)


def ask(places):
    """[(place, answer with the learned weights, answer without learning, best score, seconds)]"""
    out = []
    for p in places:
        for q in (Q["off_topic"] if p < 0 else Q["questions"][str(p)]):
            t = time.perf_counter(); b.recall(q, 1); dt = time.perf_counter() - t
            a, ref = b.workdir / "question_answer.h5", b.workdir / f"reference{len(b.brain['nights'])}_answer.h5"
            M, N = b.scores(a, ref), b.scores(a, ref, "N"); out.append((p, best(M), best(N), max(M.values()), dt))
    return np.array(out)


def right(r, places):
    r = r[np.isin(r[:, 0], places)]; return f"M {np.mean(r[:, 1] == r[:, 0]):.3f} N {np.mean(r[:, 2] == r[:, 0]):.3f}"


D1, D2, t0 = range(5), range(5, 10), time.time()
for day, places in enumerate((D1, D2), 1):
    for p in places: b.remember(facts[p]["id"], facts[p]["text"])
    b.sleep(rounds); print(f"seed {seed}: night {day} over after {time.time() - t0:.0f} s", flush=True)
    r = ask(D1 if day == 1 else [*D1, *D2, -1])
    print(f"seed {seed} after night {day}: facts of day 1 {right(r, D1)}" + ("" if day == 1 else f" | facts of day 2 {right(r, D2)}"), flush=True)
on, ok = r[:, 0] >= 0, r[:, 1] == r[:, 0]; yes = r[:, 3] >= b.min_score
print(f"seed {seed}: AUC {auc(r[on, 3], r[~on, 3]):.2f} | above min_score {b.min_score}: right {np.mean((ok & yes)[on]):.2f}, wrong {np.mean((~ok & yes)[on]):.2f}, "
      f"off-topic answered {np.mean(yes[~on]):.2f} | seconds per question: median {np.median(r[:, 4]):.1f}, max {r[:, 4].max():.1f}", flush=True)
