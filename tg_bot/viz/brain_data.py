#!/usr/bin/env python3
"""What the page /inside shows, from the files of one memory: spikes of the last night, every weight step of all nights, single cells, the last question.
The server calls build(DIR, k) for the live memory. Usage for the bundled demo: brain_data.py DEMO.db.model SIGNALS.json FORGET.json RU.json  -> brain.js
SIGNALS.json: signals.py on four phrases; FORGET.json: analysis/forget_why.py; RU.json: {facts: Russian names by place, question: the last question}."""
import base64
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT)]
import score_reinstate as SR  # noqa: E402
from llm.backends.tinyhippo import place_scores  # noqa: E402
from llm.night_sample import STEP, WIN, sample  # noqa: E402

LII, LV, K = 12005, 7203, 200
SHOW = 3                         # nights on the page: the last ones. All nights of a long life would be too much for a browser


def b64(a, kind) -> str:
    return base64.b64encode(np.asarray(a).astype(kind).tobytes()).decode()


def bits(a) -> str:
    return b64(np.packbits(np.asarray(a, bool)), "u1")


def spikes(f, key, first):
    """Event, ms from WIN[0] and cell of every spike near the replay."""
    T = float(f.attrs["epoch_ms"]); t = f[key]["spk_times"][:]; e = (t // T).astype(int); q = t - e * T; ok = (q >= WIN[0]) & (q < WIN[1]) & (e >= first)
    return e[ok] - first, (q[ok] - WIN[0]).astype(int), f[key]["spk_senders"][:][ok].astype(int) - int(f[key].attrs["gid_first"])


def pick(e, q, c, cells, n):
    """The spikes of some cells, sorted by event and time: start of every event, ms, position in `cells`."""
    pos = np.full(max(LII, LV) + 1, -1); pos[cells] = np.arange(len(cells)); m = pos[c] >= 0; e, q, c = e[m], q[m], pos[c[m]]; o = np.lexsort((q, e))
    return dict(at=b64(np.searchsorted(e[o], np.arange(n + 1)), "u4"), ms=b64(q[o], "u1"), cell=b64(c[o], "u2"))


class Brain:
    def __init__(self, d: Path, k: int) -> None:
        self.d, self.k = Path(d), k
        facts, ev, now, self.code, before = [], [], {}, [], max(0, k - SHOW)      # a place can get another fact in a later night: facts are told apart by their text
        for j in range(before + 1, k + 1):
            place = {m["slot"]: m["text"] for m in json.loads((self.d / f"night{j}_facts.json").read_text())["memories"]}; code = json.loads((self.d / f"night{j}_codes_by_place.json").read_text())
            now = {}
            for p, t in place.items():
                if t not in facts:
                    m = np.zeros(LII, bool); m[code[p]] = True; facts.append(t); self.code.append(m)
                now[p] = facts.index(t)
            with h5py.File(self.d / f"night{j}.h5") as f:
                y = f.attrs["epoch_pattern"][:int(f["lii_lv"].attrs["learn_until"])]; start = len(ev); ev += [now[int(p)] for p in y]
        self.C = np.array(self.code); F, U = len(facts), len(ev); y = np.array(ev)
        with h5py.File(self.d / f"learned{k}.h5") as f:
            skip = int(f["lii_lv"].attrs["learn_until"]) - U            # events of the nights before
            G = int(f.attrs["n_groups"]); X, Y = SR.counts(f, "ec_lii", (0, 120))[:skip + U], SR.counts(f, "ec_lv", (30, 50))[:skip + U]
            pre, post = (f["lii_lv"][n][:].astype(int) for n in ("pre_gid", "post_gid")); saved = f["lii_lv/w_M"][:]
            pre -= int(f["ec_lii"].attrs["gid_first"]); post -= int(f["ec_lv"].attrs["gid_first"]); inp, out = spikes(f, "ec_lii", skip), spikes(f, "ec_lv", skip)
        w, mx, my = np.ones(len(pre)), X[0].copy(), Y[0].copy()
        if before:                                                     # go on from the weights saved after the nights before
            with h5py.File(self.d / f"learned{before}.h5") as f:
                w = f["lii_lv/w_M"][:].astype(float)
            for a, b in zip(X[:skip], Y[:skip]):
                mx += .1 * (a - mx); my += .1 * (b - my)
        X, Y = X[skip:], Y[skip:]
        home = np.arange(LV) % G; self.T = np.stack([Y[y == i].mean(0) for i in range(F)]); self.team = np.array([np.bincount(home, t, G).argmax() for t in self.T])
        # mean weight from the cells of fact i to the group of fact j, and from all other cells to the group of fact i
        g, mean = home[post], []
        for i in range(F):
            mean += [self.C[i][pre] & (g == t) for t in self.team]
        mean += [~self.C[i][pre] & (g == self.team[i]) for i in range(F)]
        A = csr_matrix(np.array(mean, bool)).astype(float); n = A.sum(1).A1 if hasattr(A.sum(1), "A1") else np.asarray(A.sum(1)).ravel()
        order = np.argsort(post, kind="stable").reshape(LV, K)         # every cell of the output layer has K inputs
        self.cells, links, hist, keep = [], [], [], []
        for i in range(F):                                             # two cells of the group of every fact: the one that learned most and one in the middle
            team = np.flatnonzero(home == self.team[i]); own = self.C[i][pre[order[team]]]; W = saved[order[team]]
            gain = (W * own).sum(1) / own.sum(1) - (W * ~own).sum(1) / (~own).sum(1); r = np.argsort(gain)
            for c, a in ((team[r[-1]], "best"), (team[r[len(r) // 2]], "mid")):
                s = order[c]; self.cells.append(dict(fact=i, kind=a, id=int(c), s=s[np.argsort(~self.C[i][pre[s]], kind="stable")]))
        S = np.concatenate([c["s"] for c in self.cells])               # only their weights are kept after every event: all 1.4 million would take gigabytes after many nights
        for u in range(U + 1):                                         # the rule of analysis/relearn.py
            links.append(A @ w / n); hist.append(np.histogram(w, 36, (0.1, 1.9))[0]); keep.append(np.round((w[S] - .1) / 1.8 * 255).astype(np.uint8))
            if u < U:
                ex, ey = X[u] - mx, Y[u] - my; w = np.clip(w + .1 * (ex - ex.mean())[pre] * (ey - ey.mean())[post], .1, 1.9); mx += .1 * ex; my += .1 * ey
        assert np.abs(w - saved).max() < 1e-3, "the learning rule does not give the saved weights"
        links, keep = np.array(links), np.array(keep)
        for n, c in enumerate(self.cells):
            s = c.pop("s"); m = out[2] == c["id"]
            c.update(own=int(self.C[c["fact"]][pre[s]].sum()), pre=pre[s], w=b64(keep[:, n * K:(n + 1) * K], "u1"), y=Y[:, c["id"]].astype(int).tolist(),
                     spk=pick(*inp, pre[s], U), out=pick(*(v[m] for v in out), [c["id"]], U), end=w[s])
        b = self.d / f"night{k}_brain.h5"
        if not b.exists():                                             # a night from before this page: only the cortex came back from the GPU box
            sample(str(self.d / f"night{k}.h5"), str(b), json.loads((self.d / f"night{k}_codes_by_place.json").read_text()))
        movie = {}
        with h5py.File(b) as h:
            places = self.place = {i: p for p, i in now.items()}
            for r in h:
                a = h[r]; e, q, c = (a[x][:].astype(int) for x in ("event", "ms", "cell")); o = np.lexsort((q, e)); cu = a["curve"][:]
                movie[r] = dict(n=int(a.attrs["n_cells"]), shown=len(a["cells"]), at=b64(np.searchsorted(e[o], np.arange(U - start + 1)), "u4"), ms=b64(q[o], "u1"), cell=b64(c[o], "u2"),
                                own={i: bits(a["own"][p]) for i, p in places.items()}, curve={i: np.round(cu[p], 2).tolist() for i, p in places.items()})
            self.see = {r: h[r]["cells"][:] for r in ("lii", "lv")}; self.home = h["lv/home"][:]
        share = (self.C.sum(0) - 1)[None] * self.C
        self.out = dict(night=k, before=before, facts=facts, now=sorted(places), ev=ev, start=start, groups=G, win=WIN, step=STEP, movie=movie, shared=round(float((share > 0).sum() / self.C.sum()), 3),
                        link=np.round(links[:, :F * F], 4).reshape(U + 1, F, F).tolist(), rest=np.round(links[:, F * F:], 4).tolist(), hist=hist_share(hist), limit=round(float(((w > 1.89) | (w < .11)).mean()), 4),
                        cells=[{x: v for x, v in c.items() if x not in ("pre", "end")} for c in self.cells])

    def question(self) -> dict | None:
        """The last question to the cortex, if it was asked after the last night."""
        f = self.d / "question_answer.h5"
        asked = f.stat().st_mtime_ns if f.exists() else 0
        if not asked or f.stat().st_mtime < (self.d / f"learned{self.k}.h5").stat().st_mtime:
            return None
        code = np.zeros(LII, bool); code[json.loads((self.d / "question_codes.json").read_text())[0]] = True
        with h5py.File(f) as h, h5py.File(self.d / f"reference{self.k}_answer.h5") as r:
            arm = h["lii_lv/arm_of_epoch"][:]; U = int(np.flatnonzero(arm == 0)[0]); n = int((arm == 0).sum()); inp, out = spikes(h, "ec_lii", U), spikes(h, "ec_lv", U)
            ans = SR.counts(h, "ec_lv", (0, 120))[arm == 0].mean(0) - SR.counts(r, "ec_lv", (0, 120))[r["lii_lv/arm_of_epoch"][:] == 0].mean(0)
        now = self.out["now"]; s = place_scores(f, self.d / f"reference{self.k}_answer.h5"); home = np.arange(LV) % self.out["groups"]; cells = []
        for c in self.cells:                                           # the drive of one cell: spikes of its inputs in the first 120 ms, each times its weight
            m = (inp[1] >= 300 - WIN[0]) & (inp[1] < 420 - WIN[0]); x = np.bincount(inp[2][m], minlength=LII)[c["pre"]] / n; k = out[2] == c["id"]; fact = np.arange(K) < c["own"]
            cells.append(dict(on=bits(code[c["pre"]]), spk=pick(*inp, c["pre"], n), out=pick(*(v[k] for v in out), [c["id"]], n), sum=[round(float(v), 2) for v in (x[fact].sum(), x[~fact].sum(), (x * c["end"])[fact].sum(), (x * c["end"])[~fact].sum())]))
        text = json.loads((self.d / "question_texts.json").read_text())["memories"][0]["text"]
        if f.stat().st_mtime_ns != asked:      # the next question began meanwhile (then the file is gone: an OSError)
            return None
        return dict(text=text, n=n, on=bits(code), overlap=[int((code & c).sum()) for c in self.C],
                    movie=dict(lii=pick(*inp, self.see["lii"], n) | dict(own=bits(code[self.see["lii"]])), lv=pick(*out, self.see["lv"], n)), homes=b64(self.home, "u1"), team=self.team.tolist(),
                    more={i: round(float(ans[home == self.team[i]].mean()), 4) for i in now}, score={i: round(s[self.place[i]], 4) for i in now}, cells=cells)


def hist_share(h) -> list:
    return [[round(float(v), 5) for v in row / row.sum()] for row in np.array(h)]


if __name__ == "__main__":
    b = Brain(Path(sys.argv[1]), 1); sig = json.loads(Path(sys.argv[2]).read_text()); q = b.question(); ru = json.loads(Path(sys.argv[4]).read_text()); forget = json.loads(Path(sys.argv[3]).read_text())
    forget["right"] = [[int(r[0]), *map(float, r[1:])] for r in re.findall(r"^(\d{4}): A1 replayed ([\d.]+) -> ([\d.]+) \| A2 not replayed ([\d.]+) -> ([\d.]+) \| B ([\d.]+) -> ([\d.]+)",
                                                                       (ROOT / "docs/results/outputs/s119_forget.txt").read_text(), re.M)]
    out = Path(__file__).with_name("brain.js")
    out.write_text("window.B = " + json.dumps(dict(b.out, q=q, ru=ru["facts"], qru=ru["question"], sig=sig, forget=forget), ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(out, out.stat().st_size // 1024, "KB", q["score"], q["more"])
