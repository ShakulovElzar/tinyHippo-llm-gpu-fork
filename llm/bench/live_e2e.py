"""Demo: the whole chain of the live memory backend (WORKLOG §108): remember, sleep, then each question goes into the model alone.
usage: python llm/bench/live_e2e.py [SEED] [FACTS.json] [QUESTIONS.json] [ROUNDS]"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.backends import TinyHippoLiveBackend
from llm.memory_service import MemoryService

arg = dict(enumerate(sys.argv))
seed = int(arg.get(1, 202))
facts = sorted(json.load(open(arg.get(2, ROOT / "llm/bench/mem_t6_10.json")))["memories"], key=lambda m: m["slot"])
Q = json.load(open(arg.get(3, ROOT / "llm/bench/t6_questions20.json")))["questions"]
s = MemoryService(TinyHippoLiveBackend(n_slots=len(facts), workdir=ROOT / f"out/llm_live/e2e_s{seed}", seed=seed))
for m in facts:
    s.remember(m["text"], memory_id=m["id"])
t = time.time(); s.sleep(int(arg.get(4, 8))); print(f"sleep: {time.time() - t:.0f} s", flush=True)
right = n = 0
for m in facts:
    for q in Q[str(m["slot"])]:
        hit = s.recall(q, 1)[0]
        ok = hit.memory_id == m["id"]; right += ok; n += 1
        print(f"{'+' if ok else '-'} {q} -> {hit.text} ({hit.score:.2f})", flush=True)
print(f"right: {right} of {n}; seconds per answer: {sum(s.latencies('recall')) / n:.1f}")
