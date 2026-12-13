"""WORKLOG 117: Claude with the live memory. Talk 1: the user tells about themself (invented facts); a night; talk 2 in a new session: questions in other words.
Prints every tool call. usage: ANTHROPIC_API_KEY=... python llm/bench/live_talk.py SEED [SCALE=1] [ROUNDS=8]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.agent import MODEL, MemoryAgent
from llm.backends import TinyHippoLiveBackend
from llm.memory_service import MemoryService

TELL = ["Hi! I just moved to Lisbon, I work there as a marine biologist.", "My sister Clara is getting married in Porto on the 14th of June.",
        "By the way, I am allergic to penicillin, keep that in mind.", "My dog Bruno only eats salmon food, he hates chicken.",
        "I started to learn the cello, my lessons are on Thursdays.", "Nice weather today, isn't it?"]
ASK = ["Which city do I live in?", "When is Clara's wedding?", "The doctor wants to prescribe me antibiotics. Is there something I should tell them?",
       "I am in the pet shop. What should I buy for Bruno?", "On which day do I have my music lesson?", "What brand is my car?", "What is my brother's name?"]
seed, scale, rounds = (int(a) for a in (sys.argv[1:] + ["1", "8"][len(sys.argv) - 2:]))
b = TinyHippoLiveBackend(workdir=ROOT / f"out/llm_live/talk{scale}_s{seed}", seed=seed, scale=scale, **({"night_cmd": (sys.executable, "llm/gpu_night.py")} if scale == 12 else {}))
agent = MemoryAgent(MemoryService(b))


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


print(f"model {MODEL}, scale {scale}, seed {seed}, {rounds} rounds of sleep")
for x in TELL: say(x)
t = time.time(); agent.service.sleep(rounds); print(f"\n--- night: {time.time() - t:.0f} s; a new session, the conversation above is gone ---")
for x in ASK:
    agent.new_session(); say(x)
