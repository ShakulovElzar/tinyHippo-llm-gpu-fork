"""§136 sleep schedule of one seed, 12 facts: p136_sched.py SEED [ROUNDS1 ROUNDS2, default 6 20] -> the --sleep-schedule list; with --sets: A1 / A2 / B (4 facts each)"""
import sys
import numpy as np
r = np.random.default_rng(int(sys.argv[1]) + 136)
o = r.permutation(12); A1, A2, B = o[:4], o[4:8], o[8:]
if "--sets" in sys.argv:
    print(" ".join(",".join(map(str, sorted(x))) for x in (A1, A2, B)))
else:
    r1, r2 = [int(v) for v in sys.argv[2:4]] or (6, 20)
    n1 = [p for _ in range(r1) for p in r.permutation(np.r_[A1, A2])]
    n2 = [p for _ in range(r2) for p in r.permutation(np.r_[A1, B])]
    print(",".join(map(str, n1 + n2)))
