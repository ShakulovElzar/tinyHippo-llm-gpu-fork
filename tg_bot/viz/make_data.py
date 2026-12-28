#!/usr/bin/env python3
"""Write tg_bot/viz/data.js, the measured data of index.html and tech.html. usage: make_data.py CUES.json PRESETS.json
Sources: tg_bot/texts.py, the 10-fact demo memory out/llm_live/demo10.db.model (WORKLOG §139), docs/results/outputs/s139_calib_style*.txt and s119_forget.txt.
CUES.json: the 23 recall cues of that demo asked again with TinyHippoLiveBackend._ask / .scores on a copy of the memory.
PRESETS.json: 16 new questions (indirect, two facts, never said) through Claude with the bot's instructions and the same memory."""
import base64
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "tg_bot"), str(ROOT)]
import score_reinstate as SR  # noqa: E402
from texts import T  # noqa: E402

M = ROOT / "out/llm_live/demo10.db.model"
N, G = 12005, 35


def b64(a):
    return base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()


def mask(cells):
    m = np.zeros(N, bool); m[cells] = True
    return m


codes = np.stack([mask(c) for c in json.loads((M / "night1_codes_by_place.json").read_text())])
state = json.loads((M / "state.json").read_text())
D = dict(texts=T["ru"], facts=[p[1] for p in state["places"]], codes=[b64(np.packbits(c)) for c in codes],
         overlap=(codes[:, None] & codes[None]).sum(2).tolist())

with h5py.File(M / "learned1.h5") as f:
    y = np.asarray(f.attrs["epoch_pattern"][:80])
    n_lv = int(f["ec_lv"].attrs["n_cells"])
    heat = np.zeros((10, G, 32))                                    # fact x home group x 5 ms from the start of the event
    t, s = f["ec_lv/spk_times"][:], f["ec_lv/spk_senders"][:].astype(int)
    e = (t // 500).astype(int); b = ((t - e * 500 - 300) // 5).astype(int); ok = (b >= 0) & (b < 32)
    np.add.at(heat, (y[e][ok], s[ok] % G, b[ok]), 1)
    heat /= 8 * np.array([(np.arange(n_lv) % G == g).sum() for g in range(G)])[None, :, None]   # spikes per cell per event
    D["heat"], D["heatMax"] = b64(np.round(heat / heat.max() * 255)), round(float(heat.max()), 3)
    X, Y = SR.counts(f, "ec_lii", (0, 120)), SR.counts(f, "ec_lv", (30, 50))
    D["ownActive"] = [[round(float((X[y == p] > 0)[:, sel].mean()), 4) for sel in (codes[p], ~codes[p])] for p in range(10)]
    pre, post, saved = (f["lii_lv"][x][:] for x in ("pre_gid", "post_gid", "w_M"))
    w, mx, my, dev = np.ones(len(pre)), X[0].copy(), Y[0].copy(), [0]
    # strength of the synapses from the cells of a fact to the home group that answers it in sleep (its "team"), after every replay of the fact
    team = np.array([np.bincount(np.arange(n_lv) % G, Y[y == p].sum(0), G).argmax() for p in range(10)])
    own = [codes[p][pre] & (post % G == team[p]) for p in range(10)]; D["team"], D["link"] = team.tolist(), [[1.0] for _ in range(10)]
    for i in range(80):                       # the rule of analysis/relearn.py, kept after every event
        ex, ey = X[i] - mx, Y[i] - my
        w = np.clip(w + 0.1 * (ex - ex.mean())[pre] * (ey - ey.mean())[post], 0.1, 1.9); mx += 0.1 * (X[i] - mx); my += 0.1 * (Y[i] - my)
        dev.append(round(float(np.abs(w - 1).mean()), 4)); D["link"][y[i]].append(round(float(w[own[y[i]]].mean()), 4))
    assert np.abs(w - saved).max() < 1e-3, "learning rule does not give the saved weights"
D["wDev"], D["wLimit"] = dev, round(float(((w > 1.89) | (w < 0.11)).mean()), 4)

D["cues"] = []
for c in json.loads(Path(sys.argv[1]).read_text()):
    m = mask(c["code"])
    D["cues"].append(dict(q=c["q"], cue=c["cue"], s=c["s"], code=b64(np.packbits(m)), ov=(codes & m).sum(1).tolist()))

# preset questions: the demo talk (answers from the transcript), then the new ones
RU_Q = ["В каком городе я живу?", "Когда и где свадьба Клары?", "Врач хочет выписать антибиотики. Что ему сказать?", "Я в зоомагазине. Что купить Бруно?", "В какой день у меня урок музыки?",
        "За какую команду болеть сегодня?", "Как я добираюсь на работу?", "У кого день рождения в августе?", "К какому забегу я готовлюсь?", "Заказываю тайскую еду. Что попросить не класть?",
        "Как зовут моего брата?", "Где я учился?", "Какая у меня группа крови?"]
talks = (ROOT / "docs/results/outputs/s139_talk10_equal_fact.txt").read_text().split("\nUSER: ")[1:]
assert len(talks) == 13
D["presets"] = []
for i, t in enumerate(talks):
    q = t.split("\n")[0].strip()
    D["presets"].append(dict(kind="direct" if i < 10 else "none", q=RU_Q[i], en=q, want=[i] if i < 10 else [], a=re.search(r"^CLAUDE \(\d+ s\): (.*)", t, re.M | re.S)[1].strip(),
                             cues=[dict(cue=c["cue"], s=c["s"]) for c in D["cues"] if c["q"] == q]))
for p in json.loads(Path(sys.argv[2]).read_text()):
    D["presets"].append({k: p[k] for k in ("kind", "q", "en", "want", "raw", "a")} | dict(cues=[dict(cue=c["cue"], s=c["s"]) for c in p["cues"]]))

D["calib"] = {}
for n in (6, 10, 12):
    t = (ROOT / f"docs/results/outputs/s139_calib_style{n}.txt").read_text()
    r = re.findall(r"^fact-style fact +\d+ -> top +\d+ score ([\d.]+) (ok|WRONG)", t, re.M)
    D["calib"][n] = dict(ok=[float(a) for a, b in r if b == "ok"], wrong=[float(a) for a, b in r if b != "ok"],
                         off=[float(a) for a in re.search(r"^fact-style off-topic best scores: (.+)$", t, re.M)[1].split()])
t = (ROOT / "docs/results/outputs/s119_forget.txt").read_text()
D["forget"] = [[int(r[0]), *map(float, r[1:])] for r in re.findall(
    r"^(\d{4}): A1 replayed ([\d.]+) -> ([\d.]+) \| A2 not replayed ([\d.]+) -> ([\d.]+) \| B ([\d.]+) -> ([\d.]+)", t, re.M)]
assert len(D["forget"]) == 8
out = Path(__file__).with_name("data.js")
out.write_text("window.D = " + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
print(out, out.stat().st_size // 1024, "KB", len(D["cues"]), "cues", D["ownActive"], D["heatMax"])
