#!/usr/bin/env python3
"""WORKLOG 107, cost of a higher learning rate: the table of score_p103.py at two rates, seed by seed.
Usage: compare_forgetting.py TABLE_OLD.txt TABLE_NEW.txt"""
import re
import sys
from itertools import product

import numpy as np


def table(path):
    """Columns: A1 after night 1 and 2, A2 the same, B the same, then no learning for A1, A2, B."""
    rows = [line for line in open(path) if re.match(r"\d+:", line)]
    return np.array([[float(v) for v in re.findall(r"(?<![+\-\d])\d\.\d\d", line)][:9] for line in rows])


def sign_flip(d):
    return np.mean([abs((d * np.array(q)).mean()) >= abs(d.mean()) - 1e-12 for q in product([1, -1], repeat=len(d))])


def show(name, old, new):
    d = new - old
    print(f"{name}: {old.mean():+.3f} -> {new.mean():+.3f} (change {d.mean():+.3f}, positive {np.sum(d > 0)}/{len(d)}, sign-flip p {sign_flip(d):.4f})")


old, new = table(sys.argv[1]), table(sys.argv[2])
names = ["A1 after night 1", "A1 after night 2", "A2 after night 1", "A2 after night 2", "B after night 1", "B after night 2"]
for k, name in enumerate(names):
    show(name, old[:, k], new[:, k])
show("change of A2 over night 2", old[:, 3] - old[:, 2], new[:, 3] - new[:, 2])
show("A2 after night 2 minus no learning", old[:, 3] - old[:, 7], new[:, 3] - new[:, 7])
all_facts = [(3 * t[:, 1] + 3 * t[:, 3] + 4 * t[:, 5]) / 10 for t in (old, new)]
show("all 10 facts after night 2", *all_facts)
