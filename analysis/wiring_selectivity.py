"""Does a predictable (grouped or topographic) EC LII -> CA3 -> CA1 wiring make CA1 fact-selective without slots? (2026-12-16)

Offline, no simulation. Sizes of the 1% slot-free runs (§97, §134, §137): EC LII 1000 cells, fact code 300 cells (real codes
out/em/p85_codes_F_sSEED.json), EC -> CA3 SUP K 12, CA3 SUP 2640 cells, active set 10% (264, as §96), Schaffer K 500 (or 30),
CA1 4600 cells. Each stage: drive = number of active inputs; active set = top 10% (ties broken at random). This is optimistic for
CA1: the real CA1 fires 98% of cells in the burst.
Each fact is shown T times with noise (each code cell on with p 0.8, plus 5% of the other EC cells), wiring fixed.
Reported per stage: CV of the noise-free drive over cells; overlap of the active sets of two showings of the SAME fact and of
DIFFERENT facts (Jaccard; chance 0.053); decoding accuracy of the fact from the active set (nearest mean, leave-one-out).
Wiring: random (as the runs), grouped (10 groups, pre group g -> post group g, contiguous blocks), topographic (cells on a ring,
inputs drawn from a Gaussian neighbourhood, sigma 3% of the ring).
Codes: real (scattered 30% of EC LII) and a local control (each fact a contiguous band of 300 cells, as with slots).
Usage: wiring_selectivity.py [SEED ...]
"""
import itertools, json, sys
import numpy as np

N_EC, N_CA3, N_CA1, K_EC, ACT = 1000, 2640, 4600, 12, 0.10
G, SIG = 10, 0.03


def wiring(kind, n_pre, n_post, k, rng):
    """(n_post, k) presynaptic indices."""
    if kind == "random":
        return np.stack([rng.choice(n_pre, k, replace=False) for _ in range(n_post)])
    if kind == "grouped":
        bp, bq = n_pre // G, n_post // G
        return np.stack([g * bp + rng.choice(bp, min(k, bp), replace=False)
                         for g in np.minimum(np.arange(n_post) // bq, G - 1)])
    # topographic: post cell j at ring position j/n_post, inputs from a Gaussian around it
    c = np.arange(n_post) / n_post
    pos = (c[:, None] + rng.normal(0, SIG, (n_post, k))) % 1.0
    return (pos * n_pre).astype(int)


def step(active_pre, W, rng):
    """active_pre: (P, n_pre) bool -> drive (P, n_post), active (P, n_post) bool (top 10%)."""
    d = active_pre[:, W].sum(2).astype(float)
    a = np.zeros_like(d, bool)
    n_act = int(round(ACT * d.shape[1]))
    for p in range(len(d)):
        a[p, np.argsort(-(d[p] + rng.random(d.shape[1]) * 0.5))[:n_act]] = True
    return d, a


def noisy(X, rng):
    return (X & (rng.random(X.shape) < 0.8)) | (~X & (rng.random(X.shape) < 0.05))


def jac(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def scores(A):
    """A: (P, T, n) bool -> same-fact overlap, other-fact overlap, leave-one-out nearest-mean accuracy."""
    P, T, _ = A.shape
    same = np.mean([jac(A[p, i], A[p, j]) for p in range(P) for i, j in itertools.combinations(range(T), 2)])
    other = np.mean([jac(A[p, i], A[q, i]) for p, q in itertools.combinations(range(P), 2) for i in range(T)])
    hit = 0
    for p in range(P):
        for t in range(T):
            m = np.stack([(A[q].sum(0) - (A[q, t] if q == p else 0)) / (T - (q == p)) for q in range(P)])
            hit += int(np.argmax(m @ A[p, t]) == p)
    return same, other, hit / (P * T)


def cv(d):
    return float(np.mean(d.std(1) / np.maximum(d.mean(1), 1e-9)))


T = 8
seeds = sys.argv[1:] or ["202", "2222"]
for F in (3, 10):
    for s in seeds:
        codes = json.load(open(f"out/em/p85_codes_f{F}_s{s}.json"))
        real = np.zeros((F, N_EC), bool)
        for p, c in enumerate(codes):
            real[p, c] = True
        local = np.zeros((F, N_EC), bool)
        for p in range(F):
            local[p, (p * N_EC // F + np.arange(300)) % N_EC] = True
        for code_name, X in (("real", real), ("local", local)):
            print(f"F {F} seed {s} codes {code_name} (chance accuracy {1 / F:.2f})")
            for kind, k_sch in (("random", 500), ("random", 30), ("grouped", 500), ("topographic", 500)):
                rng = np.random.default_rng(int(s))
                W3, W1 = wiring(kind, N_EC, N_CA3, K_EC, rng), wiring(kind, N_CA3, N_CA1, k_sch, rng)
                d3, a3c = step(X, W3, rng); d1, _ = step(a3c, W1, rng)
                A3 = np.zeros((F, T, N_CA3), bool); A1 = np.zeros((F, T, N_CA1), bool)
                for t in range(T):
                    _, A3[:, t] = step(noisy(X, rng), W3, rng)
                    _, A1[:, t] = step(A3[:, t], W1, rng)
                r3, r1 = scores(A3), scores(A1)
                print(f"  {kind:11s} K {k_sch:3d} | CA3 CV {cv(d3):.2f} same {r3[0]:.2f} other {r3[1]:.2f} acc {r3[2]:.2f}"
                      f" | CA1 CV {cv(d1):.2f} same {r1[0]:.2f} other {r1[1]:.2f} acc {r1[2]:.2f}")
