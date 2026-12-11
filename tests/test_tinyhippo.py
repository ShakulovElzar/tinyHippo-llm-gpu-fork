"""tinyHippo LLM backend: command line, recall from the decoder table, no simulation."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from llm.backends import BACKENDS, CapacityError, MemoryBackend, TinyHippoBackend
from llm.backends.tinyhippo import decode_table
from llm.memory_service import MemoryService


def fake_h5(path, n_patterns=3, n_blocks=12, mix=None, seed=0):
    """mPFC spikes in the SWR windows; pattern q's blocks fire cell group q
    (or group mix[q], to model a model that confuses memories)."""
    rng = np.random.default_rng(seed)
    n, g0 = 30, 101
    sched = np.arange(n_blocks) % n_patterns
    t, s = [], []
    for b, q in enumerate(sched):
        grp = q if mix is None else mix[q]
        cells = g0 + grp * 10 + np.arange(10)
        for c in cells:
            k = 20
            t.append(b * 1000.0 + rng.uniform(300, 420, k))
            s.append(np.full(k, c))
        noise = rng.integers(g0, g0 + n, 30)
        t.append(b * 1000.0 + rng.uniform(300, 420, 30))
        s.append(noise)
    with h5py.File(path, "w") as f:
        f.attrs.update(n_epochs=n_blocks, n_patterns=n_patterns, epoch_ms=1000.0,
                       epoch_pattern=sched)
        g = f.create_group("mpfc")
        g.attrs.update(gid_first=g0, n_cells=n)
        g["spk_times"] = np.concatenate(t)
        g["spk_senders"] = np.concatenate(s)


def test_decode_table_separate_and_confused(tmp_path):
    fake_h5(tmp_path / "a.h5")
    assert np.allclose(decode_table(str(tmp_path / "a.h5")), np.eye(3))
    fake_h5(tmp_path / "b.h5", mix=[0, 0, 2])          # model merges memories 0 and 1
    P = decode_table(str(tmp_path / "b.h5"))
    assert P[2, 2] == 1 and P[0, :2].sum() == 1 and P[1, :2].sum() == 1


def test_backend_runs_model_and_recalls_from_table(tmp_path):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        fake_h5(cmd[cmd.index("--out-hdf5") + 1])

    b = TinyHippoBackend(n_slots=3, workdir=tmp_path, run=run)
    assert isinstance(b, MemoryBackend) and BACKENDS["tinyhippo"] is TinyHippoBackend
    b.remember("a", "Glenn L. Martin Company was founded by Glenn L. Martin.")
    b.remember("b", "Ian Marter died in the city of London.")
    assert b.recall("Who founded the Glenn L. Martin Company?", k=2) == []   # no sleep yet
    b.sleep(4)
    cmd = calls[-1]
    assert cmd[cmd.index("--n-swr") + 1] == "12" and cmd[cmd.index("--n-patterns") + 1] == "3"
    hits = b.recall("Who founded the Glenn L. Martin Company?", k=2)
    assert hits[0].memory_id == "a" and hits[0].score == 1.0
    assert b.recall("zzz", k=2) == []
    b.remember("c", "Katniss Everdeen was created by Suzanne Collins.")
    with pytest.raises(CapacityError):
        b.remember("d", "A fourth memory.")


def test_service_with_model_backend(tmp_path):
    def run(cmd, **kw):
        fake_h5(cmd[cmd.index("--out-hdf5") + 1], mix=[0, 0, 2])

    s = MemoryService(TinyHippoBackend(workdir=tmp_path, run=run))
    a = s.remember("Ian Marter died in the city of London.")
    b = s.remember("Glenn L. Martin Company was founded by Glenn L. Martin.")
    s.sleep(4)
    got = {r.memory_id: r.score for r in s.recall("Where did Ian Marter die?", k=3)}
    assert got and set(got) <= {a, b}  # the model cannot tell the two memories apart


def test_cortex_backend_command_matches_p74b(tmp_path):
    """v2: 8 sleep rounds with 3 slots give the §74b schedule (sleep 0-23, template 24-35, cut at 36, 18 cue blocks: 50% and 25% only)."""
    from llm.backends.tinyhippo import TinyHippoCortexBackend
    cmd = TinyHippoCortexBackend(workdir=tmp_path).command(24, tmp_path / "m.json", tmp_path / "o.h5")

    def last(flag):   # argparse keeps the last value of a repeated flag
        return cmd[len(cmd) - 1 - cmd[::-1].index(flag) + 1]

    assert [last(f) for f in ("--sleep-until", "--lii-lv-learn-until", "--lesion-at", "--cue-from", "--n-swr")] == \
        ["24", "24", "36", "36", "54"]
    assert last("--cue-fracs") == "0.5,0.25"
    assert last("--sleep-ca1-ec-gain") == "1.3" and last("--post-lesion-arms") == "M:4"
    assert last("--n-patterns") == "3" and last("--ec-memories") == str(tmp_path / "m.json")


def test_forget_and_slot_reuse(tmp_path):
    """forget: gone from recall at once; its slot takes a new memory, which needs a sleep before it is recalled."""
    def run(cmd, **kw):
        fake_h5(cmd[cmd.index("--out-hdf5") + 1])

    s = MemoryService(TinyHippoBackend(n_slots=3, workdir=tmp_path, run=run))
    a = s.remember("Glenn L. Martin Company was founded by Glenn L. Martin.")
    b = s.remember("Ian Marter died in the city of London.")
    s.sleep(4)
    assert [r.memory_id for r in s.recall("Glenn Martin company", k=1)] == [a]
    assert s.forget(a) and not s.forget(a) and s.count() == 1
    assert s.recall("Glenn Martin company", k=3) == []
    c = s.remember("Katniss Everdeen was created by Suzanne Collins.")
    assert s.backend.bank.slot_of(c) == 0                     # the freed slot
    assert s.recall("Katniss Everdeen", k=3) == []             # not slept on yet
    assert [r.memory_id for r in s.recall("Ian Marter", k=1)] == [b]
    s.sleep(4)
    assert [r.memory_id for r in s.recall("Katniss Everdeen", k=1)] == [c]


def test_unrelated_question_is_not_recalled(tmp_path):
    """A question that shares a word with a fact but is about something else ("Who founded Apple?") gets no answer:
    the TF-IDF match must pass the same threshold as the TF-IDF baseline before the cortex row is read."""
    b = TinyHippoBackend(n_slots=3, workdir=tmp_path, run=lambda cmd, **kw: fake_h5(cmd[cmd.index("--out-hdf5") + 1]))
    b.remember("a", "Glenn L. Martin Company was founded by Glenn L. Martin.")
    b.remember("b", "Ian Marter died in the city of London.")
    b.remember("c", "Katniss Everdeen was created by Suzanne Collins.")
    b.sleep(4)
    assert b.recall("Who founded the Glenn L. Martin Company?", k=1)[0].memory_id == "a"
    assert b.recall("Who founded Apple?", k=1) == []
    assert b.recall("Who created the iPhone?", k=1) == []
