"""WORKLOG 118: which importance does Claude give to a fact? 18 invented sentences in three classes fixed beforehand, each told in its own new session, no simulation.
usage: ANTHROPIC_API_KEY=... python llm/bench/llm_importance.py [REPEATS=2]"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from llm.agent import MODEL, MemoryAgent
from llm.backends import TfidfBackend
from llm.memory_service import MemoryService
from score_t4 import auc

SAY = {"critical": ["I am allergic to peanuts, even traces send me to hospital.", "I take warfarin every evening at eight.", "I promised my daughter to be at her school play on May 3rd.",
                    "Please remember: the spare key is with my neighbour Ana.", "My son has epilepsy, his emergency medicine is in the blue bag.", "My passport expires on the 2nd of March and I fly on the 10th."],
       "ordinary": ["I work as a bus driver in Leeds.", "My cat is called Miso.", "I grew up in a small town near Turin.", "On Tuesdays I play badminton with Tom.", "I like my coffee without sugar.", "My sister studies law."],
       "trivial": ["I had pasta for lunch today.", "The bus was five minutes late this morning.", "I just saw a pigeon on the balcony.", "My neighbour painted his fence green.", "I bought a blue pen yesterday.", "The film I saw last night was a bit too long."]}
M = {c: [] for c in SAY}
print("model", MODEL)
for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2):
    for c, sentences in SAY.items():
        for x in sentences:
            service, seen = MemoryService(TfidfBackend()), []
            keep = service.remember
            service.remember = lambda text, importance=0.5: (seen.append(importance), keep(text))[1]
            MemoryAgent(service).send(x)
            M[c].append(max(seen, default=0.0)); print(f"{c:9s} {'not stored' if not seen else f'{max(seen):.2f}':10s} {x}", flush=True)
for c, v in M.items(): print(f"{c}: mean {np.mean(v):.2f}, range {min(v):.2f}-{max(v):.2f} (0 = not stored)")
print(f"AUC critical against ordinary {auc(M['critical'], M['ordinary']):.2f}, ordinary against trivial {auc(M['ordinary'], M['trivial']):.2f}")
