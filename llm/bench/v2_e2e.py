"""Demo: LLM memory backed by the model (WORKLOG §78).

Stores the facts, runs sleep(8) (sleep, then the hippocampus is cut), then asks each question.
usage: python llm/bench/v2_e2e.py [SEED] [FACTS.json] [extra replay_scaled args...]
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from llm.backends.tinyhippo import TinyHippoCortexBackend

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 202
facts_file = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).with_name("demo_facts.json"))
data = json.load(open(facts_file))
facts = data["memories"]
b = TinyHippoCortexBackend(n_slots=len(facts), workdir=f"out/llm_cortex_n{len(facts)}", seed=seed,
                           extra_args=tuple(sys.argv[3:]))
for m in facts:
    b.remember(m["id"], m["text"])
t = time.time(); b.sleep(8); print(f"sleep(8): {time.time() - t:.0f} s, {b.last_h5}")
print("cortex table (rows = cued memory, cols = answer):\n", np.round(b.table, 2))
for q in [m["question"] for m in facts] + data.get("off_topic", []):
    print(f"{q!r} -> {[(h.memory_id, round(h.score, 2)) for h in b.recall(q, 3)]}")
