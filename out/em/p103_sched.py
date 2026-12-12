"""§103 sleep schedule of one seed: p103_sched.py SEED -> the --sleep-schedule list; with --sets: A1 / A2 / B"""
import sys
import numpy as np
r = np.random.default_rng(int(sys.argv[1]) + 103)
o = r.permutation(10); A1, A2, B = o[:3], o[3:6], o[6:]
if "--sets" in sys.argv:
    print(" ".join(",".join(map(str, sorted(x))) for x in (A1, A2, B)))
else:
    n1 = [p for _ in range(10) for p in r.permutation(np.r_[A1, A2])]
    n2 = [p for _ in range(20) for p in r.permutation(np.r_[A1, B])]
    print(",".join(map(str, n1 + n2)))
