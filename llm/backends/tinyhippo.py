"""tinyHippo backend: the spiking model holds the memory index (LLM plan option A, v1).

Design ("slots + text", chosen 2026-11-29):

- ``remember``: the memory takes the next free slot (``SlotBank``); slot s is
  model pattern s, which enters the model as its own EC LII place-field band
  (``--ec-memories``, WORKLOG §21).
- ``sleep(n)``: runs the model as a batch job (``replay_scaled.py``, the ``m1``
  relay config by default) with every stored memory and ``n`` more replay
  rounds; one round = one SWR block per slot. Each sleep re-runs the whole
  night from the start (same seed), so history is not modelled yet: a memory
  added later is replayed as if it had been there from the first block.
  A persistent network (LLM plan L3) is not built yet.
- ``recall(cue)``: the text picks the cue: TF-IDF finds the stored memory
  closest to the cue, and its slot q is the cued pattern. The model gives the
  answer: a leave-one-block-out nearest-centroid decoder on ``stage`` (mPFC by
  default) is applied to every replay block of the last run, and row q of the
  table P[q, p] (fraction of q's blocks decoded as p) ranks the memories. So the
  model can return a different memory than the one the text matched, when its
  cortical traces of the two are not separate.

Before the first sleep the model has no trace and recall returns nothing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np

from .base import CapacityError, Hit
from .slots import SlotBank
from .stub import TfidfBackend

REPO = Path(__file__).resolve().parents[2]


def write_whole(path: Path, text: str) -> None:
    """The new file or the old one, never half of one: a crash or a full disk in the middle leaves the old file."""
    new = path.with_name(path.name + ".new")
    new.write_text(text, encoding="utf-8")
    new.replace(path)


def decode_table(h5_path: str, stage: str = "mpfc") -> np.ndarray:
    """P[q, p]: fraction of pattern-q blocks that the LOO decoder labels p."""
    import h5py
    sys.path.insert(0, str(REPO / "analysis"))
    import decode_identity as D

    with h5py.File(h5_path, "r") as f:
        nb, P, ep = int(f.attrs["n_epochs"]), int(f.attrs["n_patterns"]), float(f.attrs["epoch_ms"])
        y = np.asarray(D.schedule(f, nb, P))
        g = f[stage]
        X, _ = D.binned(g["spk_times"][:], g["spk_senders"][:], int(g.attrs["gid_first"]),
                        int(g.attrs["n_cells"]), nb, ep)
    F = X.sum(2).astype(float)
    F = F - F.mean(1, keepdims=True)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    table = np.zeros((P, P))
    for i in range(nb):
        rest = np.arange(nb) != i
        best, pred = -np.inf, None
        for c in range(P):
            m = rest & (y == c)
            if not m.any():
                continue
            cen = F[m].mean(0)
            cen = cen - cen.mean()
            r = F[i] @ cen / (np.linalg.norm(cen) + 1e-12)
            if r > best:
                best, pred = r, c
        if pred is not None:
            table[y[i], pred] += 1
    return table / np.maximum(table.sum(1, keepdims=True), 1)


class TinyHippoBackend:
    name = "tinyhippo"
    min_score = 0.0   # on the cortex share; not tuned yet (benchmark, LLM plan L5). The question must first pass the TF-IDF threshold.

    def __init__(self, n_slots: int = 3, workdir: str | os.PathLike = "out/llm_model",
                 flags_file: str = "hpc/flags/m1.flags", seed: int = 202,
                 stage: str = "mpfc", extra_args: tuple[str, ...] = (),
                 run=subprocess.run) -> None:
        self.n_slots = n_slots
        self.workdir = Path(workdir)
        self.flags_file = flags_file
        self.seed = seed
        self.stage = stage
        self.extra_args = tuple(extra_args)
        self._run = run
        self.bank = SlotBank(n_slots)
        self.text = TfidfBackend()
        self.memories: dict[str, str] = {}
        self.rounds = 0
        self.table: np.ndarray | None = None
        self.last_h5: Path | None = None
        self.pending: set[int] = set()   # slots changed since the last sleep: the model has no trace of them yet

    def remember(self, memory_id: str, text: str) -> None:
        new = self.bank.slot_of(memory_id) is None
        slot = self.bank.assign(memory_id)   # raises CapacityError when full
        if new:
            self.pending.add(slot)
        self.memories[memory_id] = text
        self.text.remember(memory_id, text)

    def forget(self, memory_id: str) -> None:
        """Drop the memory now. Every sleep re-runs the night with the current memories, so the next sleep leaves it out."""
        slot = self.bank.release(memory_id)
        if slot is None:
            return
        self.pending.add(slot)
        self.memories.pop(memory_id, None)
        self.text.forget(memory_id)

    def command(self, n_blocks: int, mem_path: Path, h5_path: Path) -> list[str]:
        flags = (REPO / self.flags_file).read_text().split()
        return [sys.executable, str(REPO / "replay_scaled.py"), *flags,
                "--n-patterns", str(self.n_slots), "--ec-memories", str(mem_path),
                "--n-swr", str(n_blocks), "--seed", str(self.seed),
                "--out-hdf5", str(h5_path), "--no-figures", *self.extra_args]

    def sleep(self, n_blocks: int) -> None:
        """n_blocks replay rounds; one round = one SWR block per slot."""
        if not self.memories:
            return
        rounds = self.rounds + n_blocks
        self.workdir.mkdir(parents=True, exist_ok=True)
        tag = f"s{self.seed}_r{rounds}"
        mem_path = self.workdir / f"memories_{tag}.json"
        h5_path = self.workdir / f"model_{tag}.h5"
        mem = [{"id": mid, "text": text, "slot": self.bank.slot_of(mid)}
               for mid, text in self.memories.items()]
        mem_path.write_text(json.dumps({"source": "llm memory service", "agent": "llm",
                                        "n_slots": self.n_slots, "memories": mem},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
        cmd = self.command(rounds * self.n_slots, mem_path, h5_path)
        with open(self.workdir / f"model_{tag}.log", "w") as log:
            self._run(cmd, cwd=REPO, check=True, stdout=log, stderr=subprocess.STDOUT)
        table = self.read_table(str(h5_path), rounds)
        self.rounds, self.last_h5, self.table = rounds, h5_path, table      # all of it only now: a night that failed or cannot be read changes nothing
        self.pending.clear()

    def read_table(self, h5_path: str, rounds: int) -> np.ndarray | None:
        return decode_table(h5_path, self.stage) if rounds >= 2 else None

    def recall(self, cue: str, k: int) -> list[Hit]:
        if self.table is None:
            return []
        matched = self.text.recall(cue, k=1)
        if not matched or matched[0].score < self.text.min_score:   # no stored fact matches the question
            return []
        q = self.bank.slot_of(matched[0].memory_id)
        if q in self.pending:            # not slept on since it was stored
            return []
        row = self.table[q]
        hits = [Hit(mid, float(row[p])) for p in np.argsort(-row)
                if row[p] > 0 and p not in self.pending and (mid := self.bank.memory_in(int(p))) is not None]
        return hits[:k]

    def forget_all(self) -> None:
        self.bank.clear()
        self.text.forget_all()
        self.memories.clear()
        self.rounds = 0
        self.table = None
        self.last_h5 = None
        self.pending.clear()


def cortex_table(h5_path: str) -> np.ndarray:
    """v2 (WORKLOG §74b): P[q, p] = fraction of the post-cut cue blocks of pattern q (arm M, cue fraction > 0) whose
    EC LV response matches the template of pattern p. Template = EC LV 30-50 ms in the sleep blocks, the activity that
    taught the synapses (WORKLOG §88, §89; the wake blocks were used until then); test = EC LV 0-120 ms, minus the mean
    over the blocks with the same cue fraction. Same readout as "sleep" in analysis/score_sleep_template.py."""
    import h5py
    sys.path.insert(0, str(REPO / "analysis"))
    import score_reinstate as R

    with h5py.File(h5_path, "r") as f:
        a = f["lii_lv"].attrs
        L, U = int(a["lesion_at"]), int(a["learn_until"])
        m_arm = [w.split(":")[0] for w in a["arms"].split(",")].index("M")
        y, P = np.asarray(f.attrs["epoch_pattern"]), int(f.attrs["n_patterns"])
        arm, frac = f["lii_lv/arm_of_epoch"][:], f["cue/frac"][:]
        A, B = R.counts(f, "ec_lv", (30, 50)), R.counts(f, "ec_lv", (0, 120))
    tm = np.arange(U)
    T = np.stack([A[tm][y[tm] == p].mean(0) for p in range(P)])
    table = np.zeros((P, P))
    for fr in sorted(set(frac[L:]) - {0.0}):
        te = np.flatnonzero((np.arange(len(y)) >= L) & (arm == m_arm) & (frac == fr))
        np.add.at(table, (y[te], R.match(B[te], T).argmax(1)), 1)
    return table / np.maximum(table.sum(1, keepdims=True), 1)


class TinyHippoCortexBackend(TinyHippoBackend):
    """v2: the answer comes from the cortex alone, after the hippocampus is cut (WORKLOG §74b config).

    ``sleep(n)``: n rounds of sleep (one block per slot): the hippocampus replays every memory and the EC LII -> EC LV
    synapses learn from it (CA1 -> EC LII x 1.3 in sleep). Then 4 rounds awake with the hippocampus intact (as tested),
    the cut of CA1 -> cortex, and 6 rounds of partial cues (50% / 25% of EC LII, 3 rounds each). Tested config: 3 slots, 8
    rounds. The 0% cue rounds of §74b are left out: ``cortex_table`` never reads them (14% less run time).
    ``recall(cue)``: the text picks slot q as in v1; the model answers with row q of ``cortex_table``.
    """
    name = "tinyhippo-cortex"

    def __init__(self, n_slots: int = 3, workdir: str | os.PathLike = "out/llm_cortex",
                 flags_file: str = "hpc/flags/p67.flags", seed: int = 202, **kw) -> None:
        super().__init__(n_slots=n_slots, workdir=workdir, flags_file=flags_file, seed=seed, **kw)

    def command(self, n_blocks: int, mem_path: Path, h5_path: Path) -> list[str]:
        n = self.n_slots
        sleep_end = n_blocks                       # rounds x slots, from TinyHippoBackend.sleep
        cut = sleep_end + 4 * n
        return [*super().command(cut + 6 * n, mem_path, h5_path), "--cue-fracs", "0.5,0.25",
                "--sleep-until", str(sleep_end), "--lii-lv-learn-until", str(sleep_end),
                "--sleep-ca1-ec-gain", "1.3", "--post-lesion-arms", "M:4",
                "--lesion-at", str(cut), "--cue-from", str(cut), "--cortex-seed", str(self.seed)]

    def read_table(self, h5_path: str, rounds: int) -> np.ndarray:
        return cortex_table(h5_path)


def replay_order(importance: list[float], rounds: int) -> list[int]:
    """The night of §114: which fact is replayed in each event, as indexes into ``importance`` (0-1). The night has rounds x facts events whatever the importance
    is; every fact gets at least one, the rest goes in the ratio 36 ** importance: 0.9 gets about 4 times the replays of 0.5. Equal importance: all facts in turn."""
    n = [1] * len(importance)
    for _ in range((rounds - 1) * len(n)):
        i = max(range(len(n)), key=lambda i: 36 ** importance[i] / n[i])
        n[i] += 1
    return [i for _, i in sorted(((e + 0.5) / n[i], i) for i in range(len(n)) for e in range(n[i]))]


def place_scores(answer: str | os.PathLike, reference: str | os.PathLike, arm: str = "M") -> dict[int, float]:
    """The score of every place that has a sleep pattern: correlation of the question's mean EC LV response (0-120 ms, minus the baseline) with the pattern
    of the place (30-50 ms, all nights, minus the mean of the patterns). answer, reference: files of cortex_probe.py."""
    import h5py
    sys.path.insert(0, str(REPO / "analysis"))
    import score_reinstate as R

    def response(path):
        with h5py.File(path, "r") as f:
            k = [w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")].index(arm)
            return R.counts(f, "ec_lv", (0, 120))[f["lii_lv/arm_of_epoch"][:] == k].mean(0)

    with h5py.File(answer, "r") as f:
        U = int(f["lii_lv"].attrs["learn_until"])
        A, y = R.counts(f, "ec_lv", (30, 50))[:U], np.asarray(f.attrs["epoch_pattern"])[:U]
    p = np.unique(y)
    T = np.stack([A[y == q].mean(0) for q in p])
    s = R.unit(T - T.mean(0)) @ R.unit((response(answer) - response(reference))[None])[0]
    return {int(q): float(v) for q, v in zip(p, s)}


class TinyHippoLiveBackend:
    """v3 (plan task 8, WORKLOG §108, §109): the question itself goes into the model when it is asked; no text match picks a fact.

    ``remember``: the fact takes a free place (= CA3 sequence group) and keeps it. ``sleep(n)``: one more night, n rounds in which the
    whole network (config of §94 / §105, 1%) replays the stored facts, an important one more often (§114); the weights go on from the earlier nights
    (``analysis/join_nights.py``). Then a few questions about nothing stored are asked once: their mean EC LV response is the
    baseline that one single question needs.
    ``recall(cue)``: the cue gets a code the same way as the facts and is shown ``REPEATS`` times to the cortex alone with the learned
    weights (``cortex_probe.py``). Score = correlation of EC LV (minus the baseline) with the sleep pattern of each fact.
    Needs at least two facts (the sleep patterns are centred on their mean). Tested with 10.
    ``resume=True`` goes on from the files in ``workdir`` (after a restart of the program).
    ``background=True``: ``sleep`` returns at once; until the night is over, recall uses the weights of the nights before
    (``sleeping`` tells). A program that ends waits for the night.
    ``scale=12`` (with the true 12% DG, config of §115): a night needs a GPU, ``night_cmd`` = the program that runs it (``llm/gpu_night.py``);
    the questions need only the cortex and run here.
    """
    name = "tinyhippo-live"
    takes_importance = True
    REPEATS = 8
    NIGHT = 6 * 3600     # seconds; more than llm/gpu_night.py and tg_bot/night_box.py can take with their own limits (they stop the GPU job, this one only the program here)
    # EC LII cells (30% per code), flags, min_score: no useful threshold at 1% (§108), at 12% from seed 202 (§113)
    SCALES = {1: (1000, "--n-groups 40 --schaffer-k 94", 0.0), 12: (12005, "--scale 12 --dg-scale 12", 0.057)}
    REFERENCE = ("How do magnets work?", "What is the best way to learn to swim?", "Why is the sky blue?", "How often should I water a cactus?",
                 "What does a carpenter do?", "How is cheese made?", "What is inflation?", "Why do cats purr?", "How do I change a flat tyre?",
                 "What is the square root of 81?", "How does a refrigerator cool food?", "What should I pack for a camping trip?")

    def __init__(self, n_slots: int = 10, workdir: str | os.PathLike = "out/llm_live", seed: int = 202,
                 arms: str = "M:4", run=subprocess.run, resume: bool = False, background: bool = False,
                 scale: int = 1, night_cmd: tuple[str, ...] = (sys.executable, "replay_scaled.py")) -> None:
        self.n_slots, self.workdir, self.seed, self.arms, self._run = n_slots, Path(workdir).resolve(), seed, arms, run
        self.background, self._night = background, None
        (self.n_ec, self.scale_flags, self.min_score), self.night_cmd = self.SCALES[scale], night_cmd
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self.forget_all() if not resume else self.__dict__.update(json.loads((self.workdir / "state.json").read_text()))

    def _save(self, **new) -> None:
        """places and / or brain: first into state.json, then into this object, so both always tell the same."""
        with self._lock:
            state = {k: new[k] if k in new else getattr(self, k) for k in ("places", "brain")}
            write_whole(self.workdir / "state.json", json.dumps(state, ensure_ascii=False))
            self.__dict__.update(state)

    def ids(self) -> list[str]:
        """The memories that hold a place (MemoryService compares them with its texts at the start)."""
        return [m[0] for m in self.places if m]

    def remember(self, memory_id: str, text: str, importance: float = 0.5) -> None:
        if memory_id in self.ids():
            return
        if None not in self.places:
            raise CapacityError(f"all {self.n_slots} places are taken")
        places = list(self.places)
        places[places.index(None)] = [memory_id, text, importance]
        self._save(places=places)

    def forget(self, memory_id: str) -> None:
        """Not recalled and not replayed from now on. The learned weights stay; later nights teach other facts, and then their answers win (§149)."""
        self._save(places=[None if m and m[0] == memory_id else m for m in self.places])

    def forget_all(self) -> None:
        # places: [id, text, importance 0-1] per place. brain: after the last finished night, replaced as a whole: the id it replayed in each place, the HDF5 of all nights, its flags
        self._save(places=[None] * self.n_slots, brain={"slept": [None] * self.n_slots, "nights": [], "flags": []})

    def _do(self, cmd: list, log: str, timeout: int = 1800) -> None:
        """One program, with a limit in seconds: a program that hangs must end as an error, never as an endless wait."""
        with open(self.workdir / log, "w") as f:
            self._run([str(c) for c in cmd], cwd=REPO, check=True, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env={**os.environ, "N_EC": str(self.n_ec)})

    def _codes(self, texts: list[str], tag: str) -> list[list[int]]:
        """Text -> EC LII cells, the same projection for facts and questions. Runs in its own venv (sentence-transformers)."""
        src, out = self.workdir / f"{tag}_texts.json", self.workdir / f"{tag}_codes.json"
        src.write_text(json.dumps({"memories": [{"text": t, "slot": i} for i, t in enumerate(texts)]}), encoding="utf-8")
        self._do([REPO / "out/emb_venv/bin/python", "analysis/make_ec_codes.py", "text", src, self.n_ec * 3 // 10, self.seed, out], f"{tag}_codes.log")
        return json.loads(out.read_text())

    @property
    def sleeping(self) -> bool:
        return self._night is not None and not self._night.done()

    @property
    def night_failed(self) -> bool:
        return self._night is not None and self._night.done() and self._night.exception() is not None

    def wait(self) -> None:
        """Until the night in the background is over, however it ends."""
        if self._night is not None:
            self._night.exception()

    def not_slept(self) -> int:
        """Stored facts that cannot be recalled yet: no finished night has replayed them."""
        return sum(1 for p, m in enumerate(self.places) if m and m[0] != self.brain["slept"][p])

    def sleep(self, n_blocks: int) -> None:
        """One more night with n_blocks sleep events per stored fact on average; important facts get more of them (``replay_order``). About 28 min for 10 facts and 8 rounds on a laptop."""
        if self.sleeping:
            raise RuntimeError("the last night is not over yet")
        last, self._night = self._night, None
        if last is not None:
            last.result()                    # an error of the last night shows here, once
        places = list(self.places)           # facts stored during the night wait for the next one
        if sum(m is not None for m in places) < 2:
            raise ValueError("the live backend needs at least two stored facts")
        if not self.background:
            return self._sleep(n_blocks, places)
        pool = ThreadPoolExecutor(1)
        self._night = pool.submit(self._sleep, n_blocks, places)
        pool.shutdown(wait=False)

    def _sleep(self, n_blocks: int, places: list) -> None:
        here = [p for p, m in enumerate(places) if m]
        k = len(self.brain["nights"]) + 1
        mem, codes, h5 = (self.workdir / f"night{k}{x}" for x in ("_facts.json", "_codes_by_place.json", ".h5"))
        mem.write_text(json.dumps({"source": "llm memory service", "agent": "llm", "n_slots": self.n_slots, "memories": [
            {"id": places[p][0], "text": places[p][1], "slot": p} for p in here]}, ensure_ascii=False, indent=1), encoding="utf-8")
        code = dict(zip(here, self._codes([places[p][1] for p in here], f"night{k}")))
        codes.write_text(json.dumps([code.get(p, []) for p in range(self.n_slots)]))
        order = [here[i] for i in replay_order([(places[p] + [0.5])[2] for p in here], n_blocks)]
        flags = self.night_flags(len(order), mem, codes) + ["--sleep-schedule", ",".join(map(str, order))]
        if k > 1:
            flags += ["--noise-seed", str(self.seed + 100000 * (k - 1))]
        self._do([*self.night_cmd, *flags, "--out-hdf5", h5], f"night{k}.log", timeout=self.NIGHT)
        self.load([*self.brain["nights"], str(h5)], flags, places)

    def night_flags(self, n_events: int, mem: Path, codes: Path) -> list[str]:
        u = n_events
        return [str(x) for x in (*(REPO / "hpc/flags/p67.flags").read_text().split(), "--n-patterns", self.n_slots, *self.scale_flags.split(),
                "--ec-memories", mem, "--ec-codes", codes, "--sleep-until", u, "--lii-lv-learn-until", u, "--lesion-at", u, "--cue-from", u,
                "--n-swr", u, "--sleep-ca1-ec-gain", 1.3, "--save-epoch-weights", "--post-lesion-arms", self.arms,
                "--seed", self.seed, "--cortex-seed", self.seed)]

    def load(self, nights: list[str], flags: list[str], places: list | None = None) -> None:
        """Use these finished nights: their learned weights together. places: what the last one replayed (default: the stored facts)."""
        k = len(nights)
        self._do([sys.executable, "analysis/join_nights.py", "--final", self.workdir / f"learned{k}.h5", *nights], "join.log")
        self._ask(list(self.REFERENCE), 1, f"reference{k}", k, flags)
        self._save(brain={"slept": [m and m[0] for m in places or self.places], "nights": nights, "flags": flags})
        for j in range(1, k - 3):         # each holds the spikes of all nights before it, so together they would grow with the square of the nights; the last ones are for the page /inside
            for old in (f"learned{j}.h5", f"reference{j}_answer.h5"):
                (self.workdir / old).unlink(missing_ok=True)

    def _ask(self, texts: list[str], repeats: int, tag: str, k: int, flags: list[str]) -> Path:
        """Show the texts to the cortex as it is after night k."""
        cue, out = self.workdir / f"{tag}_cues.json", self.workdir / f"{tag}_answer.h5"
        cue.write_text(json.dumps({"codes": self._codes(texts, tag), "labels": [-1] * len(texts)}))
        self._do([sys.executable, "cortex_probe.py", self.workdir / f"learned{k}.h5", out, "--repeats", repeats, *flags, "--ec-cue-codes", cue],
                 f"{tag}_answer.log")
        return out

    def scores(self, answer: Path, reference: Path, arm: str = "M") -> dict[int, float]:
        return place_scores(answer, reference, arm)

    def recall(self, cue: str, k: int) -> list[Hit]:
        brain = self.brain                    # a night that ends now counts from the next question on
        k_nights = len(brain["nights"])
        if not k_nights:
            return []
        s = self.scores(self._ask([cue], self.REPEATS, "question", k_nights, brain["flags"]), self.workdir / f"reference{k_nights}_answer.h5")
        # a place answers only for the fact that the last night replayed there
        hits = [Hit(m[0], s[p]) for p, m in enumerate(self.places) if m and m[0] == brain["slept"][p]]
        return sorted(hits, key=lambda h: -h.score)[:k]
