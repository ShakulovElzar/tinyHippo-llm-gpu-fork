"""The pages tg_bot/viz quote the code and the bot: what they quote must exist."""

from __future__ import annotations

import ast
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIZ = ROOT / "tg_bot/viz"
PAGES = {p.name: p.read_text(encoding="utf-8") for p in VIZ.glob("*") if p.suffix in (".html", ".js") and p.name not in ("data.js", "brain.js")}
SHORT = {"bot.py": "tg_bot/bot.py", "memory.py": "tg_bot/memory.py", "tinyhippo.py": "llm/backends/tinyhippo.py", "memory_service.py": "llm/memory_service.py"}


def names(path: Path) -> set[str]:
    """Functions, classes, methods (Class.method, and the name alone) and constants of a file."""
    out = set()
    for n in ast.parse(path.read_text(encoding="utf-8")).body:
        out |= {t.id for t in getattr(n, "targets", []) if isinstance(t, ast.Name)} | {getattr(n, "name", "")}
        for m in getattr(n, "body", []) if isinstance(n, ast.ClassDef) else []:
            out |= {getattr(m, "name", ""), f"{n.name}.{getattr(m, 'name', '')}"}
        out |= {m.name for m in ast.walk(n) if isinstance(m, ast.FunctionDef)}          # the tools are functions inside build_tools
    return out


def test_every_place_in_the_code_exists():
    found = re.findall(r"([\w/]+\.py), ([A-Za-z_][\w.]*)(?=\(\)|[\"<,])", PAGES["tech.js"])
    found = [(f, n) for f, n in found if (f, n) != ("bot.py", "asyncio") and not n.endswith(".py")]
    assert len(found) > 60
    for f, n in found:
        path = ROOT / SHORT.get(f, f)
        assert path.exists() and n in names(path), f"{f}, {n}"


@pytest.mark.parametrize("page", sorted(PAGES))
def test_no_line_numbers_and_all_files_exist(page):
    assert not re.findall(r"\.py:\d", PAGES[page])               # they are wrong after the next edit
    for f in set(re.findall(r"(?:tg_bot|llm|analysis)/[\w/]+\.py", PAGES[page])):
        assert (ROOT / f).exists(), f


def test_quoted_code_is_the_real_code():
    flat = lambda s: re.sub(r"\s+", "", s).replace("\\", "")
    block = PAGES["tech.js"].split('$("fcode").innerHTML = [')[1].split("].map(")[0]
    quotes = re.findall(r'"([\w/]+\.py), \w+\(\)", `(.*?)`\]', block, re.S)
    assert len(quotes) == 4
    for f, code in quotes:
        src = flat((ROOT / f).read_text(encoding="utf-8"))
        for piece in re.split(r"…[^\n]*", code):
            assert flat(piece) in src, piece


def test_page_shows_the_texts_of_the_bot():
    sys.path.insert(0, str(ROOT / "tg_bot"))
    from texts import T
    data = json.loads(re.match(r"window\.D\s*=\s*(.*?);?\s*$", (VIZ / "data.js").read_text(encoding="utf-8"), re.S)[1])
    assert data["texts"] == T["ru"]
    fields = lambda s: sorted(set(re.findall(r"{(\w+)", s)))
    assert T["ru"].keys() == T["en"].keys()
    for lang in T:
        for k, v in T[lang].items():
            assert fields(v) == fields(T["ru"][k]) or k == "ready", (lang, k)
            assert len(re.sub(r"<[^>]+>", "", v)) < 4096, (lang, k)              # one message of Telegram
    used = set(re.findall(r'tr\(c, "(\w+)"', (ROOT / "tg_bot/bot.py").read_text(encoding="utf-8")))
    assert used <= T["ru"].keys()


def test_bundled_demo_marks_all_cells_of_a_fact():
    """A fact has several groups in CA3 and CA1 (every 10th of 35); the page once marked only the first."""
    import base64
    b = json.loads((VIZ / "brain.js").read_text(encoding="utf-8").removeprefix("window.B = ").rstrip().rstrip(";"))
    for region in ("ca3", "ca1"):
        n = [bin(int.from_bytes(base64.b64decode(v), "big")).count("1") for v in b["movie"][region]["own"].values()]
        assert n == [80] * 5 + [60] * 5 and b["movie"][region]["shown"] == 700


def test_daily_limits_survive_a_restart(tmp_path):
    """Only these functions run: importing server.py would open the live memory."""
    tree = ast.parse((VIZ / "server.py").read_text(encoding="utf-8"))
    code = compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("take", "keep", "open_used")], []), "server.py", "exec")

    def start():
        g = dict(json=json, sys=sys, time=time, PUBLIC="host", LIMIT=dict(talk=2, night=1), USED={"talk": [], "night": []}, memory=SimpleNamespace(DATA=tmp_path), emit=lambda *a, **k: None)
        exec(code, g); g["open_used"](); return g

    a = start(); assert a["take"]("talk") and a["take"]("night")
    b = start(); assert not b["take"]("night") and b["take"]("talk") and not b["take"]("talk")
    b["USED"]["night"][0] -= 24 * 3600 + 1; assert b["take"]("night")                    # a day later
    for broken in ("", "[]", '{"talk": 1, "night": []}', '{"talk": []}'):
        (tmp_path / "used.json").write_text(broken); c = start(); assert c["USED"] == {"talk": [], "night": []}
    a["memory"].DATA = tmp_path / "missing"; assert a["take"]("talk")                      # the disk fails: visitors can still write
