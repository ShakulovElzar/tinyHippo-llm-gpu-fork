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
from pathlib import Path

import numpy as np

from .base import Hit
from .slots import SlotBank
from .stub import TfidfBackend

REPO = Path(__file__).resolve().parents[2]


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
    min_score = 0.0   # not tuned yet (benchmark, LLM plan L5)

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

    def remember(self, memory_id: str, text: str) -> None:
        self.bank.assign(memory_id)          # raises CapacityError when full
        self.memories[memory_id] = text
        self.text.remember(memory_id, text)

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
        self.rounds += n_blocks
        self.workdir.mkdir(parents=True, exist_ok=True)
        tag = f"s{self.seed}_r{self.rounds}"
        mem_path = self.workdir / f"memories_{tag}.json"
        h5_path = self.workdir / f"model_{tag}.h5"
        mem = [{"id": mid, "text": text, "slot": self.bank.slot_of(mid)}
               for mid, text in self.memories.items()]
        mem_path.write_text(json.dumps({"source": "llm memory service", "agent": "llm",
                                        "n_slots": self.n_slots, "memories": mem},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
        cmd = self.command(self.rounds * self.n_slots, mem_path, h5_path)
        with open(self.workdir / f"model_{tag}.log", "w") as log:
            self._run(cmd, cwd=REPO, check=True, stdout=log, stderr=subprocess.STDOUT)
        self.last_h5 = h5_path
        self.table = decode_table(str(h5_path), self.stage) if self.rounds >= 2 else None

    def recall(self, cue: str, k: int) -> list[Hit]:
        if self.table is None:
            return []
        matched = self.text.recall(cue, k=1)
        if not matched:
            return []
        q = self.bank.slot_of(matched[0].memory_id)
        row = self.table[q]
        hits = [Hit(mid, float(row[p])) for p in np.argsort(-row)
                if row[p] > 0 and (mid := self.bank.memory_in(int(p))) is not None]
        return hits[:k]

    def forget_all(self) -> None:
        self.bank.clear()
        self.text.forget_all()
        self.memories.clear()
        self.rounds = 0
        self.table = None
        self.last_h5 = None
