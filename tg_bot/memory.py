"""One memory per Telegram chat on the GPU box, and the queue of nights (one at a time: the GPU runs one job, ~/gpu.lock).

Each chat keeps its notebook (SQLite) and its learned cortex in out/tg/CHAT_ID/. The model is the live backend of
llm/backends/tinyhippo.py at 12% with the setting of WORKLOG §138: G = 3.5 F, K = 500 * 35 / G, 16 rounds of sleep."""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anthropic import Anthropic, beta_tool  # noqa: E402

from llm.agent import LIVE_CUES, SYSTEM, MemoryAgent, build_tools  # noqa: E402
from llm.backends.tinyhippo import TinyHippoLiveBackend, write_whole  # noqa: E402
from llm.gpu_night import WAIT  # noqa: E402
from llm.memory_service import MemoryService  # noqa: E402

DATA = ROOT / "out/tg"
LOCK = os.path.expanduser("~/gpu.lock")
SEED = 202
# per size: CA3 groups, sleep rounds, "do not remember" threshold, where it was tested. 6 and 10: §104/§115/§116; 12: §138.
# Thresholds: the §113 rule on a demo memory of that size with fact-style cues (analysis/calib_live.py, §139, s139_calib_style*.txt)
SETTINGS = {6: dict(groups=35, rounds=8, thr=0.0227, src="§104, §116, §139"), 10: dict(groups=35, rounds=8, thr=0.044, src="§115, §116, §139"),
            12: dict(groups=42, rounds=16, thr=0.0385, src="§138, §139")}
SIZES = tuple(SETTINGS)
MODEL = "claude-sonnet-5-5"                 # enough for tool calls and short answers, cheaper than the agent default (Opus)
SEC_PER_EVENT, OVERHEAD = 8.0, 120          # §139 nights: 48 / 80 / 192 sleep blocks took 437 / 637 / 1587 s (build, copy, control questions included)
PROBE_ENV = {"TINYHIPPO_GPU_GEN_POOL": "0", "TINYHIPPO_GPU_NEURON_POOL": "100000", "TINYHIPPO_GPU_CUE_SLOTS": "0", "TINYHIPPO_GPU_GEN_SHARE": "1"}

BOT_SYSTEM = SYSTEM + LIVE_CUES + """

This memory runs in a Telegram bot. Facts told after a night wait for the next one (/sleep); after a second night the old facts are usually recalled better too. Write every stored fact in English, \
even when the user writes in another language: the memory encodes English text. \
Answer the user in their own language. Sleep is started by the user with the /sleep command; you cannot start it. \
If recall says that memories are not consolidated yet, tell the user to send /sleep."""


def night_minutes(size: int, n_facts: int | None = None) -> int:
    """A night replays only the stored facts: n_facts (default: a full notebook of this size) x the rounds of the size."""
    return max(1, round(((n_facts or size) * SETTINGS[size]["rounds"] * SEC_PER_EVENT + OVERHEAD) / 60))


class BoxBackend(TinyHippoLiveBackend):
    """The live backend run on the GPU box itself: questions to the cortex on NEST GPU, under the GPU lock."""

    def _do(self, cmd: list, log: str, timeout: int = 1800) -> None:
        cmd, env = [str(c) for c in cmd], {}
        if len(cmd) > 1 and cmd[1] == "cortex_probe.py":      # an hour for the lock, then its own limit (timeout ends the program under flock too)
            cmd, env, timeout = ["flock", "-w", str(WAIT), LOCK, "timeout", "-k", "30", str(timeout), *cmd, "--backend", "nestgpu"], PROBE_ENV, WAIT + timeout + 60
        with open(self.workdir / log, "w") as f:
            self._run(cmd, cwd=ROOT, check=True, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env={**os.environ, "N_EC": str(self.n_ec), **env})


def bot_tools(service: MemoryService) -> list:
    """remember with the demo's limit (at most n facts), recall and forget as in llm/agent.py; no sleep tool."""
    _, recall, _, forget = build_tools(service)

    @beta_tool
    def remember(fact: str, importance: float = 0.5) -> str:
        """Store one self-contained fact in long-term memory.

        Args:
            fact: The fact in English, phrased so it is understandable on its own.
            importance: How bad it would be for the user if this were forgotten, from 0 to 1. Sleep replays important facts more often, at the cost of the
                others, so use the whole range: about 0.9 for health, safety, promises and what the user asks to keep in mind, 0.5 for ordinary facts
                about their life, 0.1 for details that hardly matter.
        """
        b = service.backend
        if None not in b.places:
            return f"not stored: the memory is full ({b.n_slots} facts). Sleep does not free a place; offer the user to forget one of the stored facts"
        return f"stored as {service.remember(fact, importance=importance)}"

    return [remember, recall, forget]


class Chat:
    def __init__(self, chat_id: int) -> None:
        self.id, self.dir = chat_id, DATA / str(chat_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / "settings.json"
        self.cfg = json.loads(path.read_text()) if path.exists() else {"lang": None, "size": None, "mode": None, "debug": False}
        self.lock = threading.Lock()                 # one thing of this chat at a time: a message, /new, the start of a night, the wipe
        self.service = self.agent = None
        self.night_started = None                    # time.time() when this chat's night took the GPU
        if self.ready:
            self.open()

    @property
    def rounds(self) -> int:
        return SETTINGS[self.cfg["size"]]["rounds"]

    @property
    def ready(self) -> bool:
        return bool(self.cfg["size"] and self.cfg["mode"])

    def save(self) -> None:
        write_whole(self.dir / "settings.json", json.dumps(self.cfg))

    def open(self) -> None:
        n = self.cfg["size"]; s = SETTINGS[n]; g = s["groups"]
        work = self.dir / "memory.db.model"
        b = BoxBackend(n_slots=n, workdir=work, seed=SEED, scale=12, resume=(work / "state.json").exists(),
                       night_cmd=(sys.executable, str(ROOT / "tg_bot/night_box.py")))
        b.scale_flags += f" --n-groups {g} --schaffer-k {500 * 35 // g}"
        b.takes_importance = self.cfg["mode"] == "importance"
        b.min_score = s["thr"]                      # MemoryService reads it as its threshold
        self.service = MemoryService(b, db_path=str(self.dir / "memory.db"))
        self.service.db.close()                     # the bot uses the store from worker threads (one at a time, under self.lock)
        self.service.db = sqlite3.connect(self.dir / "memory.db", check_same_thread=False)
        self.agent = MemoryAgent(self.service, client=Anthropic(timeout=180), system=BOT_SYSTEM, model=MODEL)
        self.agent.tools = bot_tools(self.service)

    def reset(self) -> None:
        if self.service:
            self.service.close()
        shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)
        self.cfg = {"lang": self.cfg["lang"], "size": None, "mode": None, "debug": self.cfg["debug"]}
        self.service = self.agent = None
        self.save()

    # what the backend knows
    def facts(self) -> list[tuple[str, float, bool]]:
        b = self.service.backend
        return [(m[1], (m + [0.5])[2], m[0] == b.brain["slept"][p]) for p, m in enumerate(b.places) if m]

    def slept(self) -> bool:
        return bool(self.service and self.service.backend.brain["nights"])

    def progress(self) -> tuple[int, int]:
        """(sleep events done, events) from the night's log; (0, 0) before the simulation starts."""
        log = self.dir / f"memory.db.model/night{len(self.service.backend.brain['nights']) + 1}.log"
        if not log.exists():
            return 0, 0
        m = re.findall(r"Epoch (\d+)/(\d+) done", log.read_text(errors="ignore")[-4000:])
        return (int(m[-1][0]), int(m[-1][1])) if m else (0, 0)


class Nights:
    """FIFO of nights; a worker thread runs them one by one and calls done(chat, error, seconds)."""

    def __init__(self, done) -> None:
        self.queue: list[Chat] = []
        self.current: Chat | None = None
        self.done, self.cv = done, threading.Condition()
        threading.Thread(target=self._work, daemon=True).start()

    def add(self, chat: Chat) -> int:
        """Position in the line, 0 = starts now."""
        with self.cv:
            self.queue.append(chat)
            self.cv.notify()
            return len(self.queue) - 1 + (self.current is not None)

    def position(self, chat: Chat) -> int | None:
        with self.cv:
            if self.current is chat:
                return 0
            return self.queue.index(chat) + (self.current is not None) if chat in self.queue else None

    def wait_minutes(self, pos: int) -> int:
        """Rough wait before the night at this position starts."""
        with self.cv:
            ahead = ([self.current] if self.current else []) + self.queue[:max(0, pos - (self.current is not None))]
        total = 0
        for c in ahead:
            left = night_minutes(c.cfg["size"]) * 60
            if c is self.current and c.night_started:
                left = max(60, left - (time.time() - c.night_started))
            total += left
        return round(total / 60)

    def _work(self) -> None:
        while True:
            with self.cv:
                while not self.queue:
                    self.cv.wait()
                chat = self.current = self.queue.pop(0)
            chat.night_started = t = time.time()
            err = None
            try:
                chat.service.sleep(chat.rounds)
            except Exception as e:           # noqa: BLE001  (reported to the user)
                err = e
            chat.night_started = None        # the night is over, but the chat stays busy until done() has read the new files
            try:
                self.done(chat, err, time.time() - t)
            except Exception as e:           # noqa: BLE001  (this thread must live: it runs all the nights)
                print(f"after the night: {e!r}", file=sys.stderr, flush=True)
            finally:
                with self.cv:
                    self.current = None
