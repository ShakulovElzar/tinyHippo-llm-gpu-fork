#!/usr/bin/env python3
"""WORKLOG 126, control for the second rule: the twin on the forgetting schedule with a lower learning rate; the noise is scaled with it, so only the weight limits
(0.1, 1.9) matter less. Usage (repository root): twin_rate.py DIR"""
import sys
import numpy as np
d = sys.argv[1]; sys.argv = ["twin_test.py", d]      # no seeds: only the functions of twin_test are used
import twin_test as t
for eta in (.1, .03, .01, .003):
    t.ETA, t.NOISE, R = eta, 1500 * eta, []
    for s in "2222 2323 2424 2525 2626 2727 2828 2929".split():
        o = t.twin(f"{d}/p91_codes_f10_s{s}.json", f"{d}/p91_probes_f10_s{s}.json", t.sched("p103_sched.py", s, 5, 20), int(s), {30, 170})
        R.append([np.mean((a == l)[np.isin(l, x)]) for x in t.sets(d, "p110_sets.txt", s) for a, l in (o[30], o[170])])
    R = np.array(R); print(f"rate {eta}: A1 %.2f -> %.2f, A2 %.2f -> %.2f, B %.2f -> %.2f" % tuple(R.mean(0)), "| A2 change per seed", *(f"{v:+.2f}" for v in R[:, 3] - R[:, 2]), flush=True)
