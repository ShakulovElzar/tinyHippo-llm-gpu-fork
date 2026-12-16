#!/usr/bin/env python3
"""Threshold of "do not remember" for a live memory of the demo facts (llm/bench/live_talk12.py), by the rule of §113:
largest share of right answers above it minus share of off-topic cues above it. Two cue styles, each calibrated on its own:
  keywords    short key words (the cues of analysis/calib_live12.py)
  fact-style  a statement in the style of a stored fact, without the answer (§139: the cortex scores these higher)
Cues are NOT the questions of live_talk12.py and NOT the statements of analysis/cue_style10.py.
usage: calib_live.py WORKDIR (a finished live memory, e.g. out/llm_live/demo10.db.model)"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.backends import TinyHippoLiveBackend

KEYWORDS = [("Lisbon", "city where the user lives"), ("Clara wedding date", "sister getting married Porto"), ("penicillin allergy", "allergic to medicine"),
            ("Bruno dog food", "what the dog eats"), ("cello lessons", "music lesson day"), ("Benfica football club", "favourite team"),
            ("Vespa scooter", "how the user gets to work"), ("grandmother Rosa birthday", "who turns ninety"), ("half marathon race", "running event in March"),
            ("coriander dislike", "food the user hates"), ("gym locker number", "locker at the gym"), ("Moby Dick book", "what the user is reading")]
KEY_OFF = ["user's brother name", "user's blood type", "university the user attended", "user's car brand", "user's favourite colour", "user's job title",
           "user's phone number", "user's wife", "user's home address", "user's shoe size", "vacation in Japan", "user's piano teacher", "user's cat",
           "user's salary", "dentist appointment", "user's birthday", "user's favourite movie", "user's children", "user's diet vegetarian", "user's tattoo"]
FACTS = [("The user lives in a city.", "The user moved to a new city."),
         ("The user's sister is getting married.", "Clara is getting married on a certain date."),
         ("The user has an allergy to a drug.", "The user is allergic to an antibiotic."),
         ("The user has a dog that eats a certain food.", "Bruno the dog only eats one kind of food."),
         ("The user takes lessons on a musical instrument.", "The user's music lessons are on a certain day."),
         ("The user supports a football team.", "The user has a favourite sports club."),
         ("The user drives something to work.", "The user gets to work in a certain way."),
         ("The user's grandmother has a birthday soon.", "A family member of the user turns ninety."),
         ("The user is training for a running race.", "The user runs a half marathon."),
         ("The user hates the taste of a herb.", "There is a food the user cannot stand."),
         ("The user has a locker at the gym.", "The user's gym locker has a number."),
         ("The user is reading a novel.", "The user reads a book at the moment.")]
FACT_OFF = ["The user has a brother.", "The user knows their blood type.", "The user studied at a university.", "The user owns a car.",
            "The user has a favourite colour.", "The user works in a certain job.", "The user has a phone number.", "The user is married.",
            "The user lives at a home address.", "The user has a certain shoe size.", "The user went on vacation to Japan.", "The user has a piano teacher.",
            "The user has a cat.", "The user earns a salary.", "The user has a dentist appointment.", "The user has a birthday of their own.",
            "The user has a favourite movie.", "The user has children.", "The user is vegetarian.", "The user has a tattoo."]

work = Path(sys.argv[1])
n = len(json.loads((work / "state.json").read_text())["places"])
b = TinyHippoLiveBackend(n_slots=n, workdir=work, seed=202, scale=12, resume=True)
k = len(b.brain["nights"]); ref = b.workdir / f"reference{k}_answer.h5"


def best(cue):
    s = b.scores(b._ask([cue], b.REPEATS, "calib", k, b.brain["flags"]), ref)
    p = max(s, key=s.get)
    return p, s[p]


print(f"memory {work}, {n} facts, night {k}")
for style, facts, off_cues in (("keywords", KEYWORDS, KEY_OFF), ("fact-style", FACTS, FACT_OFF)):
    right = [(i, *best(c)) for i, pair in enumerate(facts[:n]) for c in pair]
    off = [best(c)[1] for c in off_cues]
    for i, p, v in right:
        print(f"{style} fact {i:2d} -> top {p:2d} score {v:.3f} {'ok' if p == i else 'WRONG'}", flush=True)
    print(f"{style} off-topic best scores: {' '.join(f'{v:.3f}' for v in sorted(off))}")
    share = lambda t: (np.mean([p == i and v >= t for i, p, v in right]), np.mean([p != i and v >= t for i, p, v in right]), np.mean([v >= t for v in off]))
    cand = sorted({v for *_, v in right} | set(off))
    g, t = max((share(t)[0] - share(t)[2], t) for t in cand)
    print(f"{style}: recall@1 {np.mean([p == i for i, p, _ in right]):.2f} ({len(right)} cues) | best threshold {t:.4f}: "
          "right answered {:.2f}, wrong answered {:.2f}, off-topic answered {:.2f}".format(*share(t)))
    for t0 in (0.044, 0.057):
        print(f"{style} at {t0}: right answered {share(t0)[0]:.2f}, wrong answered {share(t0)[1]:.2f}, off-topic answered {share(t0)[2]:.2f}", flush=True)
