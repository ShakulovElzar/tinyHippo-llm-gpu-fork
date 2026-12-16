#!/usr/bin/env python3
"""Threshold of "do not remember" for a live memory with 12 facts (the rule of §113: largest share of right answers above it
minus off-topic questions above it). Cues are written like Claude's recall cues, NOT the questions of llm/bench/live_talk12.py.
usage: calib_live12.py WORKDIR (a finished live memory, e.g. out/llm_live/demo12.db.model)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.backends import TinyHippoLiveBackend

FACT = [("Lisbon", "city where the user lives"), ("Clara wedding date", "sister getting married Porto"), ("penicillin allergy", "allergic to medicine"),
        ("Bruno dog food", "what the dog eats"), ("cello lessons", "music lesson day"), ("Benfica football club", "favourite team"),
        ("Vespa scooter", "how the user gets to work"), ("grandmother Rosa birthday", "who turns ninety"), ("half marathon race", "running event in March"),
        ("coriander dislike", "food the user hates"), ("gym locker number", "locker at the gym"), ("Moby Dick book", "what the user is reading")]
OFF = ["user's brother name", "user's blood type", "university the user attended", "user's car brand", "user's favourite colour", "user's job title",
       "user's phone number", "user's wife", "user's home address", "user's shoe size", "vacation in Japan", "user's piano teacher", "user's cat",
       "user's salary", "dentist appointment", "user's birthday", "user's favourite movie", "user's children", "user's diet vegetarian", "user's tattoo"]
b = TinyHippoLiveBackend(n_slots=12, workdir=Path(sys.argv[1]), seed=202, scale=12, resume=True)
k = len(b.brain["nights"]); ref = b.workdir / f"reference{k}_answer.h5"


def best(cue):
    s = b.scores(b._ask([cue], b.REPEATS, "calib", k, b.brain["flags"]), ref)
    p = max(s, key=s.get)
    return p, s[p]


right = [(i, *best(c)) for i, pair in enumerate(FACT) for c in pair]
off = [best(c)[1] for c in OFF]
r1 = np.mean([p == i for i, p, _ in right])
for i, p, v in right:
    print(f"fact {i:2d} -> top {p:2d} score {v:.3f} {'ok' if p == i else 'WRONG'}")
print(f"off-topic best scores: {' '.join(f'{v:.3f}' for v in sorted(off))}")
cand = sorted({v for *_, v in right} | set(off))
gain = [(np.mean([p == i and v >= t for i, p, v in right]) - np.mean([v >= t for v in off]), t) for t in cand]
g, t = max(gain)
print(f"recall@1 {r1:.2f} ({len(right)} cues) | best threshold {t:.4f}: right answered {np.mean([p == i and v >= t for i, p, v in right]):.2f}, "
      f"wrong answered {np.mean([p != i and v >= t for i, p, v in right]):.2f}, off-topic answered {np.mean([v >= t for v in off]):.2f}")
print(f"at 0.057: right answered {np.mean([p == i and v >= .057 for i, p, v in right]):.2f}, off-topic answered {np.mean([v >= .057 for v in off]):.2f}")
