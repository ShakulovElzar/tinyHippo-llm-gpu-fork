"""WORKLOG 118 B: Claude stores ten facts and gives each its importance; a short night with replays by importance against the same night with equal importance.
Every question goes into the model alone. usage: ANTHROPIC_API_KEY=... python llm/bench/live_importance.py SEED [SCALE=12] [ROUNDS=2]"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.agent import MemoryAgent
from llm.backends import TinyHippoLiveBackend
from llm.memory_service import MemoryService

# the first two are critical; the order in which they are told is drawn per seed
SAY = [("I am allergic to peanuts, even traces send me to hospital.", ["What food is dangerous for me?", "Do I have an allergy?", "May I eat a peanut butter sandwich?"]),
       ("Keep in mind that my son has epilepsy and his emergency medicine is in the blue bag.", ["Where is the medicine for my son?", "What illness does my son have?", "What is in the blue bag?"]),
       ("I work as a bus driver in Leeds.", ["What is my job?", "Where do I drive a bus?"]), ("My cat is called Miso.", ["What is the name of my cat?", "Who is Miso?"]),
       ("I grew up in a small town near Turin.", ["Where did I spend my childhood?", "Did I grow up in Italy near Turin?"]), ("On Tuesdays I play badminton with Tom.", ["Which sport do I play with Tom?", "What do I do on Tuesdays?"]),
       ("I like my coffee without sugar.", ["How do I drink my coffee?", "Do I take sugar in coffee?"]), ("My sister studies law.", ["What does my sister study?", "Who in my family wants to be a lawyer?"]),
       ("I collect old postcards.", ["What do I collect?", "Which hobby do I have with old cards?"]), ("My favourite season is autumn.", ["Which season do I like best?", "Do I prefer autumn or spring?"])]
seed, scale, rounds = (int(a) for a in (sys.argv[1:] + ["12", "2"][len(sys.argv) - 2:]))
new = lambda name: TinyHippoLiveBackend(workdir=ROOT / f"out/llm_live/{name}{scale}_s{seed}", seed=seed, scale=scale, **({"night_cmd": (sys.executable, "llm/gpu_night.py")} if scale == 12 else {}))
a, b = new("importance"), new("equal")
agent, said = MemoryAgent(MemoryService(a)), []
for i in np.random.default_rng(seed).permutation(len(SAY)):
    n, before = sum(m is not None for m in a.places), list(a.places)
    for _ in range(5):                  # Claude sometimes splits a sentence into two facts; there are ten places, so the sentence is told again in a new session
        a.places = list(before); agent.new_session(); agent.send(SAY[i][0]); stored = [m for m in a.places[n:] if m]
        if len(stored) == 1: break
        print(f"seed {seed}: told again, {len(stored)} facts stored from: {SAY[i][0]}", flush=True)
    assert len(stored) == 1
    said.append(i); print(f"seed {seed}: {stored[0][2]:.2f} {stored[0][1]}", flush=True)
for mid, text, _ in a.places: b.remember(mid, text)          # the control: the same texts in the same places, equal importance
out = {}
for name, m in (("equal", b), ("importance", a)):
    m.sleep(rounds); ok = [[m.recall(q, 1)[0].memory_id == a.places[p][0] for q in SAY[i][1]] for p, i in enumerate(said)]
    out[name] = np.array([np.mean(v) for v in ok])[np.argsort(said)]
    print(f"seed {seed}, {name}: 2 critical {out[name][:2].mean():.2f}, 8 others {out[name][2:].mean():.2f}, per fact {out[name].round(2).tolist()}", flush=True)
print(f"seed {seed}: change of the critical facts {out['importance'][:2].mean() - out['equal'][:2].mean():+.2f}, of the others {out['importance'][2:].mean() - out['equal'][2:].mean():+.2f}")
