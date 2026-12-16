"""Claude with the live memory at 12%, 12 facts and 16 rounds of sleep (the §138 setting: G 42, K 416, every fact replayed equally).
Three phases, so the night can run before a live call and the questions during it:
  tell   talk 1: the user tells 12 facts about themself and one sentence about the weather
  night  one night of 16 rounds on the GPU box (llm/gpu_night.py)
  ask    talk 2: each question in a new session; 12 in other words, 3 about things never said
usage: ANTHROPIC_API_KEY=... python llm/bench/live_talk12.py PHASE [SEED=202] [DB=out/llm_live/demo12.db] [--importance] [--fact-cues] [--facts=12] [--rounds=16]
--fact-cues: Claude writes recall cues as fact-style sentences (llm.agent.LIVE_CUES) with the threshold calibrated for them (§139)
--importance: Claude's importance sets how often each fact is replayed (§114, §131); the night still has 16 x 12 events
The same memory can then be asked by hand: python -m llm.agent --backend tinyhippo-live --scale 12 --db DB"""
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.agent import LIVE_CUES, SYSTEM, MemoryAgent
from llm.backends import TinyHippoLiveBackend
from llm.memory_service import MemoryService

TELL = ["Hi! I just moved to Lisbon.", "My sister Clara is getting married in Porto on the 14th of June.",
        "By the way, I am allergic to penicillin, keep that in mind.", "My dog Bruno only eats salmon food, he hates chicken.",
        "I started to learn the cello, my lessons are on Thursdays.", "Nice weather today, isn't it?",
        "My favourite football club is Benfica.", "I drive an old red Vespa scooter to work.",
        "My grandmother Rosa turns ninety on the 3rd of August.", "I am running the Lisbon half marathon in March.",
        "I can't stand coriander, it tastes like soap to me.", "My locker at the gym is number 47.",
        "I am reading Moby Dick at the moment, very slowly."]
ASK = ["Which city do I live in now?", "When and where is Clara's wedding?", "The doctor wants to prescribe me antibiotics. Is there something I should tell them?",
       "I am in the pet shop. What should I buy for Bruno?", "On which day do I have my music lesson?", "Which team should I watch tonight?",
       "How do I get to work?", "Whose birthday is coming up in August?", "What race am I training for?",
       "I am ordering Thai food. Anything I should ask them to leave out?", "I am at the gym. Which locker is mine?", "Which book am I reading?",
       "What is my brother's name?", "Where did I study?", "What is my blood type?"]
imp = "--importance" in sys.argv
opt = lambda name, d: int(next((a.split("=")[1] for a in sys.argv if a.startswith(f"--{name}=")), d))
n_facts, rounds = opt("facts", 12), opt("rounds", 16)   # --facts=10 --rounds=8: the setting of §116 (111 of 112 right, threshold 0.057)
argv = [a for a in sys.argv if not a.startswith("--")]
TELL = [x for x in TELL if x == TELL[5] or TELL.index(x) - (TELL.index(x) > 5) < n_facts]
ASK = ASK[:n_facts] + ASK[-3:]
phase = argv[1]
seed = int(argv[2]) if len(argv) > 2 else 202
db = argv[3] if len(argv) > 3 else "out/llm_live/demo12.db"
Path(db).parent.mkdir(parents=True, exist_ok=True)
work = Path(db + ".model")
b = TinyHippoLiveBackend(n_slots=n_facts, workdir=work, seed=seed, scale=12, resume=(work / "state.json").exists(),
                         night_cmd=(sys.executable, "llm/gpu_night.py"))
g = max(35, n_facts * 7 // 2)                         # 35 CA3 groups up to 10 facts (§104, §116); 3.5 F above (§122, §138)
b.scale_flags += f" --n-groups {g} --schaffer-k {500 * 35 // g}"
b.takes_importance = imp                              # off: every fact replayed 16 times, as in §138
fact_cues = "--fact-cues" in sys.argv
THR = {(12, False): 0.044, (10, True): 0.044, (12, True): 0.0385}   # §113 rule on the demo memories (§139); 0.057 was set at 10 facts (§113)
b.min_score = THR.get((n_facts, fact_cues), b.min_score)
service = MemoryService(b, db_path=db)
MODEL = "claude-sonnet-5-5"     # talk 1 of the first two demos (2026-12-15) ran with claude-opus-5-5
agent = MemoryAgent(service, model=MODEL, system=SYSTEM + LIVE_CUES if fact_cues else SYSTEM)


def say(text):
    n, t = len(agent.messages), time.time(); answer = agent.send(text); print(f"\nUSER: {text}")
    for m in agent.messages[n + 1:]:
        for c in m["content"] if isinstance(m["content"], list) else []:
            kind = c["type"] if isinstance(c, dict) else c.type
            if kind == "tool_use":
                print(f"   tool: {c.name} {dict(c.input)}")
            elif kind == "tool_result":
                r = c["content"]; print("   memory: " + (r if isinstance(r, str) else "".join(x["text"] for x in r)).replace("\n", "\n           "))
    print(f"CLAUDE ({time.time() - t:.0f} s): {answer}", flush=True)


print(f"model {MODEL}, scale 12, seed {seed}, {n_facts} facts, {rounds} rounds, threshold {service.min_score}, phase {phase}, importance {'on' if imp else 'off'}, cues {'fact-style' if fact_cues else 'key words'}, memories stored {service.count()}")
if phase == "tell":
    for x in TELL:
        say(x)
    print(f"\nstored: {service.count()} facts")
elif phase == "night":
    t = time.time(); service.sleep(rounds); print(f"\n--- night of {rounds} rounds: {time.time() - t:.0f} s ---")
elif phase == "ask":
    for x in ASK:
        agent.new_session(); say(x)
service.close()
