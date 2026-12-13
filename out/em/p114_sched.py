"""§114 sleep schedule of one seed: p114_sched.py SEED HI LO -> --sleep-schedule list: 2 important facts (drawn per seed) HI times, the others LO times, mixed
order; with --sets: 'SEED important others'"""
import sys
import numpy as np
r = np.random.default_rng(int(sys.argv[1]) + 114); o = r.permutation(10); I = o[:2]
if "--sets" in sys.argv:
    print(sys.argv[1], *(",".join(map(str, sorted(x))) for x in (I, o[2:])))
else:
    hi, lo = int(sys.argv[2]), int(sys.argv[3])
    print(",".join(map(str, r.permutation(np.concatenate([np.full(hi if p in I else lo, p) for p in range(10)])))))
