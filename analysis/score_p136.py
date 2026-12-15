#!/usr/bin/env python3
"""WORKLOG 136: rule of the 12-fact two-night test from the score_p103.py tables at eta 0.1 (control) and eta 0.5 (run).
Groups A1, A2, B have 4 facts each, so 'all 12' is their plain mean. Usage: score_p136.py TABLE_ETA0.1.txt TABLE_ETA0.5.txt"""
import re, sys
from itertools import product
import numpy as np


def table(path):
    """Per seed: A1, A2, B after night 1 and after night 2 (columns 0-5), no learning A1, A2, B (6-8)."""
    rows = [line for line in open(path) if re.match(r"\d+:", line)]
    return np.array([[float(v) for v in re.findall(r"(?<![+\-\d])\d\.\d\d", line)][:9] for line in rows])


def flip(d):
    return np.mean([abs((d * np.array(q)).mean()) >= abs(d.mean()) - 1e-12 for q in product([1, -1], repeat=len(d))])


old, new = table(sys.argv[1]), table(sys.argv[2])
all_old, all_new = old[:, [1, 3, 5]].mean(1), new[:, [1, 3, 5]].mean(1)
for name, k in (("A1 after night 2", 1), ("A2 after night 2", 3), ("B after night 2", 5), ("A2 after night 1", 2)):
    d = new[:, k] - old[:, k]; print(f"{name}: eta 0.1 {old[:, k].mean():.3f}, eta 0.5 {new[:, k].mean():.3f}, change {d.mean():+.3f}, above 0 {np.sum(d > 0)}/{len(d)}, p {flip(d):.4f}")
d = all_new - all_old
print(f"all 12 after night 2 per seed, eta 0.5: {' '.join(f'{v:.3f}' for v in all_new)}; eta 0.1: {' '.join(f'{v:.3f}' for v in all_old)}")
print(f"all 12 after night 2: eta 0.1 {all_old.mean():.3f}, eta 0.5 {all_new.mean():.3f}, change {d.mean():+.3f}, above 0 {np.sum(d > 0)}/{len(d)}, p {flip(d):.4f}")
a = all_new.mean() >= .80; dA2 = (new[:, 3] - old[:, 3]).mean(); b = dA2 >= -.05 and d.mean() >= 0
print(f"(a) all 12 at eta 0.5 >= 0.80: {'holds' if a else 'fails'} | (b) A2 change {dA2:+.3f} >= -0.05 and all-12 change {d.mean():+.3f} >= 0: {'holds' if b else 'fails'} -> {'PASS' if a and b else 'FAIL'}")
