"""§109: schedules and codes of the two nights of one seed (the A1 / A2 / B split of §103): p109_prep.py SEED ROUNDS"""
import json, sys
import numpy as np
s, R = int(sys.argv[1]), int(sys.argv[2])
r = np.random.default_rng(s + 103); o = r.permutation(10); A1, A2, B = o[:3], o[3:6], o[6:]
C = json.load(open(f"out/em/p85_codes_f10_s{s}.json"))
for n, (facts, known) in enumerate(((np.r_[A1, A2], set(A1) | set(A2)), (np.r_[A1, B], set(range(10)))), 1):
    open(f"out/em/p109_s{s}_n{n}.sched", "w").write(",".join(str(p) for _ in range(R) for p in r.permutation(facts)))
    json.dump([c if p in known else [] for p, c in enumerate(C)], open(f"out/em/p109_s{s}_n{n}.codes", "w"))
