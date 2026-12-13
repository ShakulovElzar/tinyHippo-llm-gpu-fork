#!/usr/bin/env python3
"""WORKLOG 118 B, exploratory: one question is read against a baseline = the mean response to 12 reference questions. General ones (the backend) against personal ones about
things never said. Same recorded nights, same answers, only the baseline differs. Usage (repository root): baseline_check.py NIGHT_DIR ...  (out/llm_live/{equal,importance}12_sSEED)"""
import ast, json, subprocess, sys
from pathlib import Path
import h5py, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from llm.backends import TinyHippoLiveBackend as B
from score_reinstate import counts, unit

PERSONAL = ("What is my shoe size?", "Where did I leave my umbrella?", "Which film did I watch last week?", "What is the name of my dentist?", "When is my next haircut?",
            "What did I have for breakfast?", "Who is my landlord?", "Which phone do I use?", "How tall am I?", "What is my favourite song?", "Where do I buy my clothes?", "Who taught me to swim?")
src = (ROOT / "llm/bench/live_importance.py").read_text(); i = src.index("SAY = ") + 6; SAY = ast.literal_eval(src[i:src.index("]\nseed") + 1]); K = 8
for d in map(Path, sys.argv[1:]):
    d = d.resolve(); seed = int(d.name.split("_s")[1]); b = B(workdir=d, seed=seed, scale=12, resume=True); told = np.random.default_rng(seed).permutation(len(SAY))
    q = [(p, t) for p, k in enumerate(told) for t in SAY[k][1]]; texts = [t for _, t in q] + [*B.REFERENCE, *PERSONAL]; lab = np.array([p for p, _ in q]); n = len(q)
    cue, out = d / "baseline_cues.json", d / "baseline_answer.h5"; cue.write_text(json.dumps({"codes": b._codes(texts, "baseline"), "labels": [*lab.tolist(), *[-1] * 24]}))
    subprocess.run([sys.executable, "cortex_probe.py", str(d / "learned1.h5"), str(out), "--repeats", str(K), *b.brain["flags"], "--ec-cue-codes", str(cue)], cwd=ROOT, check=True, capture_output=True)
    with h5py.File(out) as f:
        U = int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]; A = counts(f, "ec_lv", (30, 50))[:U]; R = counts(f, "ec_lv", (0, 120))[U:].reshape(K, len(texts), -1)
    T = np.stack([A[y == p].mean(0) for p in range(10)]); X = unit(T - T.mean(0)); crit = np.isin(lab, [p for p, k in enumerate(told) if k < 2]); Q = R[:, :n].mean(0)
    for name, base in (("general", R[0, n:n + 12].mean(0)), ("personal", R[0, n + 12:].mean(0)), ("the questions themselves", Q.mean(0))):
        ok = (unit(Q - base) @ X.T).argmax(1); c = np.bincount(ok, minlength=10)
        print(f"{d.name}, baseline {name}: 2 critical {np.mean((ok == lab)[crit]):.2f}, 8 others {np.mean((ok == lab)[~crit]):.2f}, all 22 {np.mean(ok == lab):.2f}, most answers to one place {c.max()}", flush=True)
