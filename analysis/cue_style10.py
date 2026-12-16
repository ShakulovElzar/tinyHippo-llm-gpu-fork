#!/usr/bin/env python3
"""Which cue style does the cortex recognise best on a live 10-fact memory (demo §139)? Exploratory, no rule.
Styles: Claude's first keyword cue from the demo, the user's question, a statement in the style of the stored fact.
usage: cue_style10.py WORKDIR"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.backends import TinyHippoLiveBackend

CUES = [  # (place, keyword cue of the demo, user's question, fact-style statement)
    (0, "user lives in city", "Which city do I live in now?", "The user lives in the city they moved to."),
    (1, "Clara wedding", "When and where is Clara's wedding?", "The user's sister Clara is getting married."),
    (2, "allergy antibiotics", "The doctor wants to prescribe me antibiotics. Is there something I should tell them?", "The user is allergic to a medicine."),
    (3, "Bruno", "I am in the pet shop. What should I buy for Bruno?", "The user's dog Bruno eats a special food."),
    (4, "music lesson", "On which day do I have my music lesson?", "The user has music lessons on a weekday."),
    (5, "favorite team watch game tonight", "Which team should I watch tonight?", "The user's favourite football club."),
    (6, "commute to work", "How do I get to work?", "The user rides a vehicle to work."),
    (7, "birthday August", "Whose birthday is coming up in August?", "A relative of the user has a birthday in August."),
    (8, "training for race", "What race am I training for?", "The user is running a race."),
    (9, "allergy food allergic dislikes avoid ingredients", "I am ordering Thai food. Anything I should ask them to leave out?", "The user dislikes a food ingredient."),
]
b = TinyHippoLiveBackend(n_slots=10, workdir=Path(sys.argv[1]), seed=202, scale=12, resume=True)
k = len(b.brain["nights"]); ref = b.workdir / f"reference{k}_answer.h5"
res = {s: [] for s in ("keywords", "question", "fact-style")}
for p, *cues in CUES:
    for style, cue in zip(res, cues):
        sc = b.scores(b._ask([cue], b.REPEATS, "style", k, b.brain["flags"]), ref)
        top = max(sc, key=sc.get); res[style].append((top == p, sc[top] if top == p else 0, sc[top]))
        print(f"fact {p} {style:10s} top {top} score {sc[top]:.3f} {'ok' if top == p else 'WRONG'}  | {cue}", flush=True)
for style, r in res.items():
    r = np.array(r)
    print(f"{style:10s}: right first {r[:, 0].mean():.2f}, right and above 0.057 {np.mean((r[:, 0] == 1) & (r[:, 2] >= .057)):.2f}, mean best score {r[:, 2].mean():.3f}")
