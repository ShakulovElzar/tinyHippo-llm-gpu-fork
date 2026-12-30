"""What happens to a stored fact when something breaks: a full disk, a crash between two files, a night that fails."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from llm.backends import KeywordBackend, TinyHippoBackend, TinyHippoLiveBackend, tinyhippo
from llm.memory_service import MemoryService

REPO = Path(__file__).resolve().parents[1]


def live(d, resume=False, **kw):
    return TinyHippoLiveBackend(n_slots=3, workdir=d / "model", resume=resume, **kw)


def disk_full(monkeypatch):
    def write(self, *a, **k):
        with open(self, "w") as f:
            f.write('{"places": [')            # half a file, then the error
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(Path, "write_text", write)


def test_failed_save_changes_nothing(tmp_path, monkeypatch):
    s = MemoryService(live(tmp_path), str(tmp_path / "m.db"))
    a = s.remember("Fact one.", importance=0.9)
    before = (tmp_path / "model/state.json").read_text()
    with monkeypatch.context() as m:
        disk_full(m)
        with pytest.raises(OSError):
            s.remember("Fact two.")
        with pytest.raises(OSError):
            s.forget(a)
    assert (tmp_path / "model/state.json").read_text() == before
    assert s.count() == 1 and s.backend.ids() == [a]                       # the text and the place still tell the same
    assert s.forget(a) and s.count() == 0 and s.backend.ids() == []


def test_failed_save_after_a_night_keeps_the_old_brain(tmp_path, monkeypatch):
    b = live(tmp_path)
    monkeypatch.setattr(b, "_do", lambda *a, **k: None)
    monkeypatch.setattr(b, "_ask", lambda *a, **k: None)
    with monkeypatch.context() as m:
        disk_full(m)
        with pytest.raises(OSError):
            b.load(["night1.h5"], [])
    assert b.brain["nights"] == []


def test_start_repairs_a_crash_between_the_two_files(tmp_path):
    db = str(tmp_path / "m.db")
    s = MemoryService(live(tmp_path), db)
    a, b = s.remember("Fact one.", importance=0.95), s.remember("Fact two.")
    s.close()
    # the crash came after the text of c was written and before its place, and after the text of b was deleted and before its place was freed
    con = sqlite3.connect(db)
    con.execute("INSERT INTO memories (id, text, created_at, sleeps_at_creation, importance) VALUES ('c', 'Fact three.', 0, 0, 0.7)")
    con.execute("DELETE FROM memories WHERE id = ?", (b,))
    con.commit(); con.close()
    s = MemoryService(live(tmp_path, resume=True), db)
    assert {(m[1], m[2]) for m in s.backend.places if m} == {("Fact one.", 0.95), ("Fact three.", 0.7)}
    assert s.forget("c") and s.backend.ids() == [a]


def test_more_texts_than_places_does_not_stop_the_start(tmp_path):
    db = str(tmp_path / "m.db")
    MemoryService(live(tmp_path), db).close()
    con = sqlite3.connect(db)
    con.executemany("INSERT INTO memories (id, text, created_at, sleeps_at_creation) VALUES (?, ?, 0, 0)", [(str(i), f"Fact {i}.") for i in range(4)])
    con.commit(); con.close()
    s = MemoryService(live(tmp_path, resume=True), db)
    assert s.backend.ids() == ["0", "1", "2"] and s.forget("3") and s.forget("0")


def test_old_file_without_importance_opens(tmp_path):
    db = str(tmp_path / "m.db")
    con = sqlite3.connect(db)
    con.executescript("""CREATE TABLE memories (id TEXT PRIMARY KEY, text TEXT NOT NULL, session TEXT, created_at REAL NOT NULL, sleeps_at_creation INTEGER NOT NULL);
                         INSERT INTO memories VALUES ('a', 'An old fact.', NULL, 0, 0);""")
    con.close()
    s = MemoryService(live(tmp_path), db)
    s.remember("A new fact.", importance=0.8)
    assert [m[1:] for m in s.backend.places if m] == [["An old fact.", 0.5], ["A new fact.", 0.8]]
    s.close()
    assert MemoryService(live(tmp_path, resume=True), db).count() == 2


@pytest.mark.parametrize("given, kept", [("nan", 0.5), (7, 1.0), (-1, 0.0)])
def test_importance_stays_between_0_and_1(tmp_path, given, kept):
    s = MemoryService(live(tmp_path))
    s.remember("A fact.", importance=float(given))
    assert s.backend.places[0][2] == kept
    json.loads((tmp_path / "model/state.json").read_text(), parse_constant=pytest.fail)


@pytest.mark.parametrize("fails", [False, True])
def test_background_night_counts_only_when_it_is_over(tmp_path, monkeypatch, fails):
    import threading
    go = threading.Event()
    b = live(tmp_path, background=True)

    def night(n, places):
        go.wait(20)
        if fails:
            raise RuntimeError("GPU gone")

    monkeypatch.setattr(b, "_sleep", night)
    s = MemoryService(b, str(tmp_path / "m.db"))
    s.remember("One."), s.remember("Two.")
    s.sleep(4)
    assert s.sleep_blocks == 0
    go.set()
    b.wait()
    assert s.sleep_blocks == (0 if fails else 4)


def test_v1_failed_night_gives_no_answer_of_the_old_fact(tmp_path, monkeypatch):
    b = TinyHippoBackend(n_slots=2, workdir=tmp_path, run=lambda *a, **k: None)
    monkeypatch.setattr(b, "read_table", lambda *a: np.eye(2))
    b.remember("a", "Glenn Martin founded a company."), b.remember("b", "Ian Marter died in London.")
    b.sleep(1)
    b.forget("a"), b.remember("c", "Katniss Everdeen was created by Suzanne Collins.")

    def broken(*a):
        raise OSError("no table")

    monkeypatch.setattr(b, "read_table", broken)
    with pytest.raises(OSError):
        b.sleep(1)
    assert b.recall("Katniss Everdeen", k=1) == [] and b.rounds == 1


def test_every_program_has_a_time_limit(tmp_path):
    seen = []
    live(tmp_path, run=lambda cmd, **kw: seen.append(kw["timeout"]))._do(["x"], "x.log")
    assert seen == [1800]
    with pytest.raises(subprocess.TimeoutExpired):
        live(tmp_path)._do([sys.executable, "-c", "import time; time.sleep(30)"], "x.log", timeout=1)


def test_a_memory_lives_longer_than_100_nights(tmp_path):
    """The list of all replays was an HDF5 attribute of at most 64 KB: a night after about 40 could never be finished."""
    U, nights = 96, 120

    def h5(path, first):
        with h5py.File(path, "w", libver="latest") as f:
            f.attrs.update(n_epochs=U, n_patterns=12, epoch_ms=500.0, swr_fwd_start=300.0, epoch_pattern=np.arange(U) % 12)
            for key in ("ec_lii", "ec_lv"):
                g = f.create_group(key)
                g.attrs.update(gid_first=0, n_cells=12)
                g["spk_times"], g["spk_senders"] = np.arange(U) * 500.0 + 340, np.arange(U) % 12
            g = f.create_group("lii_lv")
            g.attrs.update(arms="M:4", learn_until=U, eta=0.1, win_pre=[0.0, 120.0], win_post=[30.0, 50.0])
            g["arm_of_epoch"], g["pre_gid"], g["post_gid"] = np.full(U, -1), np.arange(12), np.arange(12)

    h5(tmp_path / "n.h5", 0)
    subprocess.run([sys.executable, str(REPO / "analysis/join_nights.py"), "--final", str(tmp_path / "all.h5"), *[str(tmp_path / "n.h5")] * nights], check=True)
    with h5py.File(tmp_path / "all.h5") as f:
        assert len(f.attrs["epoch_pattern"]) == U * nights and f["lii_lv"].attrs["learn_until"] == U * nights


def test_only_the_last_files_of_all_nights_stay(tmp_path, monkeypatch):
    b = live(tmp_path)
    monkeypatch.setattr(b, "_do", lambda cmd, log, **k: Path(cmd[3]).write_text("x"))
    monkeypatch.setattr(b, "_ask", lambda *a, **k: None)
    for k in range(1, 8):
        b.load([f"night{j}.h5" for j in range(1, k + 1)], [])
    assert sorted(p.name for p in (tmp_path / "model").glob("learned*")) == ["learned4.h5", "learned5.h5", "learned6.h5", "learned7.h5"]


def test_half_written_file_is_never_seen(tmp_path):
    f = tmp_path / "state.json"
    tinyhippo.write_whole(f, "old")
    with pytest.raises(UnicodeEncodeError):
        tinyhippo.write_whole(f, "new \ud800")
    assert f.read_text() == "old"


def test_plain_backends_still_work(tmp_path):
    s = MemoryService(KeywordBackend(), str(tmp_path / "m.db"))
    s.remember("Bruno drives a Volvo.", importance=0.9)
    s.close()
    assert MemoryService(KeywordBackend(), str(tmp_path / "m.db")).recall("Volvo")[0].text == "Bruno drives a Volvo."
