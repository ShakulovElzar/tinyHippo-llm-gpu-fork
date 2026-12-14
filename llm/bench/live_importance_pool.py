"""WORKLOG 131 C: importance from Claude with different critical facts on every seed. Two steps, so that Claude's part does not wait for the GPU:
  tell:  ANTHROPIC_API_KEY=... python llm/bench/live_importance_pool.py tell        Claude stores the ten facts of every seed (pool_facts.json)
  night: python llm/bench/live_importance_pool.py night SEED [SCALE=12] [ROUNDS=2] [FACTS.json]   night by importance against the same night with equal importance
         TINYHIPPO_NIGHT: another program for the 12% night (a night the queue of the box has already run)
All questions of a night go to the cortex in one run, 8 times each; every question is read alone against the baseline of the backend, as `recall` does."""
import json, os, sys
from pathlib import Path
import h5py, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from llm.backends import TinyHippoLiveBackend
POOL = json.loads((ROOT / "llm/bench/importance_pool.json").read_text()); SAY = POOL["critical"] + POOL["ordinary"]; SEEDS = [3838 + 101 * i for i in range(12)]
FACTS = ROOT / "docs/results/outputs/s131_pool_facts.json"


def draw():
    """{seed: the ten sentences in the order they are told}: 2 of the 12 critical facts, every one on two seeds, no pair twice; the 8 ordinary ones"""
    r = np.random.default_rng(131)
    while True:
        pairs = np.concatenate([r.permutation(12).reshape(6, 2) for _ in range(2)])
        if len({tuple(sorted(p)) for p in pairs.tolist()}) == 12: break
    return {s: np.random.default_rng(s).permutation([*p, *range(12, 20)]).tolist() for s, p in zip(SEEDS, pairs.tolist())}


def tell():
    from llm.agent import MODEL, MemoryAgent
    from llm.backends import TfidfBackend
    from llm.memory_service import MemoryService
    out = json.loads(FACTS.read_text()) if FACTS.exists() else {"model": MODEL, "seeds": {}}
    for s, told in draw().items():
        if str(s) in out["seeds"]: continue
        rows = []
        for i in told:                      # every sentence in its own new session, as in 118; a sentence stored as several facts or none is told again
            for _ in range(40):
                seen, service = [], MemoryService(TfidfBackend()); keep = service.remember
                service.remember = lambda text, importance=0.5: (seen.append((text, importance)), keep(text))[1]
                MemoryAgent(service).send(SAY[i][0])
                if len(seen) == 1: break
                print(f"seed {s}: told again, {len(seen)} facts stored from: {SAY[i][0]}", flush=True)
            assert len(seen) == 1
            rows.append([i, *seen[0]]); print(f"seed {s}: {seen[0][1]:.2f} {seen[0][0]}", flush=True)
        out["seeds"][str(s)] = rows; FACTS.write_text(json.dumps(out, ensure_ascii=False, indent=1))


def night(seed, scale=12, rounds=2, facts=FACTS):
    from score_reinstate import counts, unit
    rows = json.loads(Path(facts).read_text())["seeds"][str(seed)]; q = [(p, t) for p, (i, *_) in enumerate(rows) for t in SAY[i][1]]; lab = np.array([p for p, _ in q]); res = {}
    for name in ("equal", "importance"):
        m = TinyHippoLiveBackend(workdir=ROOT / f"out/llm_live/pool_{name}{scale}_s{seed}", seed=seed, scale=scale, **({"night_cmd": (sys.executable, os.environ.get("TINYHIPPO_NIGHT", "llm/gpu_night.py"))} if scale == 12 else {}))
        for p, (_, text, imp) in enumerate(rows): m.remember(f"f{p}", text, *([imp] if name == "importance" else []))
        m.sleep(rounds); out = m._ask([t for _, t in q], m.REPEATS, "questions", 1, m.brain["flags"])
        with h5py.File(out) as f, h5py.File(m.workdir / "reference1_answer.h5") as g:
            U = int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]; A = counts(f, "ec_lv", (30, 50))[:U]
            Q = counts(f, "ec_lv", (0, 120))[f["lii_lv/arm_of_epoch"][:] == 0].reshape(m.REPEATS, len(q), -1).mean(0); B = counts(g, "ec_lv", (0, 120))[g["lii_lv/arm_of_epoch"][:] == 0].mean(0)
        T = np.stack([A[y == p].mean(0) for p in range(len(rows))]); s = unit(Q - B) @ unit(T - T.mean(0)).T
        own = s[np.arange(len(q)), lab]; mar = own - (s.sum(1) - own) / (len(rows) - 1); hit = s.argmax(1) == lab
        res[name] = {"replays": np.bincount(y, minlength=len(rows)).tolist(), "recall": [hit[lab == p].mean() for p in range(len(rows))], "margin": [mar[lab == p].mean() for p in range(len(rows))]}
        crit = [p for p, r in enumerate(rows) if r[0] < 12]; oth = [p for p in range(len(rows)) if p not in crit]
        print(f"seed {seed}, {name}: critical {np.mean([res[name]['recall'][p] for p in crit]):.2f}, others {np.mean([res[name]['recall'][p] for p in oth]):.2f}, replays {res[name]['replays']}", flush=True)
    (ROOT / f"out/llm_live/pool{scale}_s{seed}.json").write_text(json.dumps({"seed": seed, "facts": [r[0] for r in rows], **res}))


if __name__ == "__main__":
    tell() if sys.argv[1] == "tell" else night(int(sys.argv[2]), *(int(a) for a in sys.argv[3:5]), *sys.argv[5:6])
