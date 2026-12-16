"""Claude agent with episodic memory tools (remember / recall / sleep / forget).

The agent decides what to store and when to look things up; the memory
service holds the text and the backend holds the index. Interactive use:

    python -m llm.agent --backend tfidf --db out/agent_memory.sqlite

Credentials come from the environment (ANTHROPIC_API_KEY or an
`ant auth login` profile). Type `/sleep [n]` to run consolidation between
"sessions", `/quit` to exit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from subprocess import SubprocessError

import anthropic
from anthropic import beta_tool

from .backends import BACKENDS
from .memory_service import MemoryService

MODEL = "claude-opus-5-5"

SYSTEM = """You are an assistant with a long-term episodic memory that persists across \
conversations. You do not remember earlier conversations on your own; anything you \
want to keep must be stored with the `remember` tool, and anything from the past must \
be looked up with `recall`.

Store one self-contained fact per `remember` call, written so it makes sense without \
the conversation (names, not pronouns). Store facts about the user and their world \
that they would expect you to know later; skip small talk.

When a question may depend on something said earlier, call `recall` before answering. \
Build the cue from the user's own key words (names, objects, verbs), in the user's \
language; if nothing comes back, try once more with other words from the question. Recall results come with a score (higher is better, the scale depends on the memory backend) and can be wrong; if nothing relevant \
comes back, say that you do not remember rather than guessing.

When the user asks you to forget something, `recall` it first, then call `forget` with \
the id of the matching memory."""


# Opt-in addition to SYSTEM for the live spiking memory (§139): its cortex scores a fact-style sentence higher than bare key words.
LIVE_CUES = """

Recall cues for this memory: write each cue as one short English sentence in the style of a stored fact. Name what you \
are looking for, but not the answer (you do not know it), e.g. "The user's cat has a name." or "The user works at a certain \
company." Do not pass a bare list of key words or the user's question. If nothing comes back, try once more with another \
such sentence. This replaces the advice above and in the recall tool about key words and about the language of the cue."""

def build_tools(service: MemoryService) -> list:
    @beta_tool
    def remember(fact: str, importance: float = 0.5) -> str:
        """Store one self-contained fact in long-term memory.

        Args:
            fact: The fact, phrased so it is understandable on its own.
            importance: How bad it would be for the user if this were forgotten, from 0 to 1. Sleep replays important facts more often, at the cost of the
                others, so use the whole range: about 0.9 for health, safety, promises and what the user asks to keep in mind, 0.5 for ordinary facts
                about their life, 0.1 for details that hardly matter.
        """
        mid = service.remember(fact, importance=importance)
        return f"stored as {mid}"

    @beta_tool
    def recall(cue: str, k: int = 3) -> str:
        """Look up memories matching a partial cue. Returns up to k memories, best first.

        Args:
            cue: Key words from the user's question, in their language, e.g. "Alice dentist appointment".
            k: Maximum number of memories to return.
        """
        hits = service.recall(cue, k=max(1, min(int(k), 10)))
        new = getattr(service.backend, "not_slept", int)()
        note = [f"({new} stored memories cannot be recalled yet: memory is still consolidating" + ("" if getattr(
            service.backend, "sleeping", False) else ", it needs a sleep") + ")"] if new else []
        return "\n".join([f"[{h.memory_id}] (score {h.score:.2f}) {h.text}" for h in hits] + note) or "no matching memories"

    @beta_tool
    def sleep(n_blocks: int = 1) -> str:
        """Run offline consolidation of stored memories. Use only when the user asks you to rest or sleep.

        Args:
            n_blocks: Number of consolidation blocks to run.
        """
        service.sleep(max(1, int(n_blocks)))
        if getattr(service.backend, "sleeping", False):
            return f"sleep of {n_blocks} block(s) started in the background; new facts can be recalled when it is over"
        return f"slept {n_blocks} block(s); total {service.sleep_blocks}"

    @beta_tool
    def forget(memory_id: str) -> str:
        """Delete one stored memory. Use only when the user asks to forget something; find its id with recall first.

        Args:
            memory_id: The id in square brackets from a recall result, e.g. "3f2a9c1b7d40".
        """
        return f"forgot {memory_id}" if service.forget(memory_id) else f"no memory with id {memory_id}"

    return [remember, recall, sleep, forget]


class MemoryAgent:
    def __init__(self, service: MemoryService, client: anthropic.Anthropic | None = None,
                 model: str = MODEL, effort: str = "medium", system: str = SYSTEM) -> None:
        self.service = service
        self.system = system
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.tools = build_tools(service)
        self.messages: list = []

    def new_session(self) -> None:
        """Start a fresh conversation: only the memory service carries over."""
        self.messages = []

    def send(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        runner = self.client.beta.messages.tool_runner(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            tools=self.tools,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=self.messages,
        )
        final = None
        for message in runner:
            final = message
            # mirror history: the runner keeps its own copy and does not expose it
            self.messages.append({"role": "assistant", "content": message.content})
            tool_response = runner.generate_tool_call_response()
            if tool_response is not None:
                self.messages.append(tool_response)
        if final is None:
            return ""
        if final.stop_reason == "refusal":
            return "[declined]"
        return "".join(b.text for b in final.content if b.type == "text")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="tfidf")
    ap.add_argument("--db", default=":memory:", help="SQLite file for the content store")
    ap.add_argument("--scale", type=int, default=1, choices=[1, 12], help="tinyhippo-live: size of the model in %%; 12 runs the nights on the GPU box")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    args = ap.parse_args()

    kw = {}
    if args.backend == "tinyhippo-live":     # sleep in the background; with --db the trained weights are kept next to the database
        work = Path("out/llm_live" if args.db == ":memory:" else args.db + ".model")
        kw = dict(background=True, workdir=work, resume=args.db != ":memory:" and (work / "state.json").exists(), scale=args.scale,
                  **({"night_cmd": (sys.executable, "llm/gpu_night.py")} if args.scale == 12 else {}))
    service = MemoryService(BACKENDS[args.backend](**kw), db_path=args.db)
    agent = MemoryAgent(service, effort=args.effort)
    print(f"memory agent ({args.backend}, {service.count()} memories). /sleep [n], /new, /quit")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/new":
            agent.new_session()
            print("(new session)")
            continue
        if line.startswith("/sleep"):
            parts = line.split()
            try:
                service.sleep(int(parts[1]) if len(parts) > 1 else 1)
            except (RuntimeError, ValueError, SubprocessError) as e:
                print(f"(no sleep: {e})")
                continue
            agent.new_session()
            print("(sleep started in the background; new session)" if getattr(service.backend, "sleeping", False) else f"(slept; total {service.sleep_blocks} blocks; new session)")
            continue
        print(agent.send(line))
    service.close()


if __name__ == "__main__":
    main()
