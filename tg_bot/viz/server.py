#!/usr/bin/env python3
"""Live web version of the Telegram bot: the same memory (tg_bot/memory.py), Claude and model, and every real step is sent to the page as an event.
Nights run on the GPU box through llm/gpu_night.py (they wait for ~/gpu.lock there), questions to the cortex run here on the CPU.
usage: .venv/bin/python tg_bot/viz/server.py [PORT]     then open http://127.0.0.1:8377
Only this computer can open it. Data: out/web/live/. Key: ANTHROPIC_API_KEY or ~/.config/tinyhippo/anthropic_key.
With --public HOST (the name in the address, behind a tunnel with https that talks to 127.0.0.1) anybody can open it: all visitors share the one memory and see
the same chat at the same time. The limits of LIMIT hold then, because each message costs money and each night takes the GPU."""
import base64
import json
import os
import queue
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(ROOT), str(ROOT / "analysis")]
KEY = Path.home() / ".config/tinyhippo/anthropic_key"
if "ANTHROPIC_API_KEY" not in os.environ and KEY.exists():
    os.environ["ANTHROPIC_API_KEY"] = KEY.read_text().strip()

import anthropic  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402

import memory  # noqa: E402  (tg_bot/memory.py)
from brain_data import Brain  # noqa: E402
from llm import gpu_night  # noqa: E402
from llm.backends.tinyhippo import TinyHippoLiveBackend  # noqa: E402
from texts import T  # noqa: E402

ARGS = sys.argv[1:]
PUBLIC = ARGS.pop(ARGS.index("--public") + 1) if "--public" in ARGS else ""
PORT = int(next((a for a in ARGS if a.isdigit()), 8377))
LIMIT = dict(talk=300, night=20)     # for all visitors of a public server together, in 24 hours; talk = messages and pairs of phrases to compare
DEMO = ROOT / "out/llm_live/demo10.db"
os.environ["TINYHIPPO_NIGHT_ERASE"] = "1"      # gpu_night.py: the texts of the visitors do not stay on the GPU box
memory.DATA = ROOT / "out/web"

# ---------- events ----------
CLIENTS: list[queue.Queue] = []
LAST: dict = {}                  # the newest event of each kind that a page opened later still needs
MSGS: list[dict] = []
LOG: list[dict] = []
STEPS: list[dict] = []           # what happened since the last message of the user: the story of the simple page
LOOK: dict = {}                  # English text of a fact or cue -> {ru, q, hint, cells}: only for the eyes, the memory never reads it
LOOKING = threading.Lock()
ERASED = 0                       # how many times the memory was erased: what was asked for an older one is dropped

USED: dict = {"talk": [], "night": []}     # times of the uses in the last 24 hours; used.json keeps them over a restart


def take(kind: str) -> bool:
    """Count one use against the limits of a public server; False = over."""
    USED[kind] = [t for t in USED[kind] if time.time() - t < 24 * 3600]
    if PUBLIC and len(USED[kind]) >= LIMIT[kind]:
        emit("msg", who="bot", key="limit", text="Сообщения на сегодня закончились, приходи завтра." if kind == "talk" else "Снов на сегодня больше нет, видеокарта одна. Приходи завтра.")
        return False
    USED[kind].append(time.time())
    try:
        keep("used.json", USED)
    except OSError as e:                 # a full disk: the count goes on in RAM
        print(f"used.json not saved: {e!r}", file=sys.stderr, flush=True)
    return True


def open_used() -> None:
    try:
        d = json.loads((memory.DATA / "used.json").read_text())
        USED.update({k: [float(t) for t in d[k]] for k in USED})
    except (OSError, ValueError, TypeError, KeyError):      # no file yet or a damaged one
        pass


def keep(name: str, what: dict) -> None:
    f = memory.DATA / name; new = f.with_suffix(".new")
    new.write_text(json.dumps(what, ensure_ascii=False)); new.replace(f)      # never half a file


def said(e) -> str:
    """An error for the page; strangers do not see paths and names of machines."""
    return "внутренняя ошибка, попробуй ещё раз" if PUBLIC else str(e)[:300]


def emit(kind: str, **kw) -> None:
    e = {"kind": kind, "t": time.time(), **kw}
    if kind == "msg":
        MSGS.append(e)
        if e["who"] == "me":
            STEPS.clear()
    if kind in ("msg", "step", "code", "scores"):
        STEPS.append(e)
    if kind in ("scores", "code", "heat", "night", "cmd"):
        LAST[kind + kw.get("node", "")] = e
    elif kind in ("edge", "proc"):
        LOG.append(e); del LOG[:-80]
    for q in list(CLIENTS):
        try:
            q.put_nowait(e)
        except queue.Full:               # a browser that does not read; events() ends its connection, and it loads everything anew when it comes back
            q.lost = True


def edge(a: str, b: str, text: str, data: str = "") -> None:
    emit("edge", a=a, b=b, text=text, data=data)


def bot(key: str, **kw) -> None:
    emit("msg", who="bot", key=key, args=kw, html=T["ru"][key].format(**{k: escape(v) if isinstance(v, str) else v for k, v in kw.items()}))


def b64(a) -> str:
    return base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()


# ---------- pictures and Russian names for the page ----------
AUX: queue.Queue = queue.Queue()


def names(texts: list) -> list[dict]:
    """Russian name, English fact-style sentence, a question and a hint for each text (a small Claude model)."""
    r = anthropic.Anthropic(timeout=90, max_retries=1).messages.create(model="claude-haiku-5-5", max_tokens=8000, messages=[{"role": "user", "content":
        "For every text in this JSON list give: ru = the same content in simple natural Russian, addressed to the user as «ты», at most 10 words, no final dot, no words like «помни», no past tense that needs the user's gender (keep it general if the text is general); "
        "en = the same content as one English sentence about 'The user' (keep the text if it is English already); "
        "q = a short natural Russian question the user could ask later in the first person to get exactly this fact back, without giving the answer away; "
        "hint = a short Russian first-person request for advice where this fact matters but is not named. "
        "Answer with a JSON list of objects only, same order.\n" + json.dumps(texts, ensure_ascii=False)}])
    out = json.loads(re.search(r"\[.*\]", "".join(b.text for b in r.content if b.type == "text"), re.S)[0])
    assert len(out) == len(texts)
    return out


def encode(texts: list) -> list:
    """The cells of any text, by the same program as for facts and questions, away from the files of the memory."""
    with tempfile.TemporaryDirectory() as d:
        t, c = Path(d, "t.json"), Path(d, "c.json")
        t.write_text(json.dumps({"memories": [{"text": x, "slot": i} for i, x in enumerate(texts)]}), encoding="utf-8")
        subprocess.run([str(ROOT / "out/emb_venv/bin/python"), "analysis/make_ec_codes.py", "text", str(t), "3601", str(memory.SEED), str(c)],
                       cwd=ROOT, check=True, capture_output=True, timeout=600, env={**os.environ, "N_EC": "12005"})
        return json.loads(c.read_text())


def pack(cells: list) -> str:
    return b64(np.packbits(np.isin(np.arange(12005), cells)))


def look(text: str, era: int, **kw) -> None:
    with LOOKING:
        if era == ERASED:
            LOOK.setdefault(text, {}).update(kw); emit("look", text=text, **kw); keep("look.json", LOOK)


def want(texts: list, cells: bool = True) -> None:
    """Ask for what is still missing for these texts; it arrives as "look" events."""
    era = ERASED
    n = [t for t in texts if "q" not in LOOK.get(t, {})]; c = [t for t in texts if cells and "cells" not in LOOK.get(t, {})]
    if n:
        AUX.put(lambda: [look(t, era, **{k: x[k] for k in ("ru", "q", "hint")}) for t, x in zip(n, names(n))])
    if c:
        AUX.put(lambda: [look(t, era, cells=pack(x)) for t, x in zip(c, encode(c))])


def answer(era: int, kind: str, **kw) -> None:
    """The result of a comparison goes to all visitors, but not after somebody erased everything."""
    with LOOKING:
        if era == ERASED:
            emit(kind, **kw)


def compare(era: int, a: str, b: str) -> None:
    """Two texts of the user side by side: how many cells they share."""
    try:
        x = names([a, b]); ca, cb = encode([i["en"] for i in x])
    except Exception as e:               # noqa: BLE001  (shown on the page)
        return answer(era, "compare", error=said(e))
    answer(era, "compare", a=a, b=b, en=[i["en"] for i in x], cells=[pack(ca), pack(cb)], same=len(set(ca) & set(cb)))


def signal(era: int, a: str, b: str) -> None:
    """How two phrases become codes, with the numbers in between, for /inside."""
    try:
        with tempfile.TemporaryDirectory() as d:
            s, o = Path(d, "s.json"), Path(d, "o.json")
            s.write_text(json.dumps([x["en"] for x in names([a, b])]), encoding="utf-8")
            subprocess.run([str(ROOT / "out/emb_venv/bin/python"), "tg_bot/viz/signals.py", str(s), str(o)], cwd=ROOT, check=True, capture_output=True, timeout=600)
            r = json.loads(o.read_text())
    except Exception as e:               # noqa: BLE001  (shown on the page)
        return answer(era, "signal", error=said(e))
    answer(era, "signal", ru=[a, b], **r)


BRAIN: list = [None, None]               # which night the page /inside was built for, and its data
BRAINING = threading.Lock()


def inside() -> dict:
    """Spikes, weights and single cells of the live memory after its last night; {} before the first one."""
    c = CHAT; b = c.service and c.service.backend; k = len(b.brain["nights"]) if b else 0
    if not k:
        return {}
    with BRAINING:
        key = (k, (b.workdir / f"learned{k}.h5").stat().st_mtime)
        if BRAIN[0] != key:
            BRAIN[1] = Brain(b.workdir, k); BRAIN[0] = key
        night = BRAIN[1]                 # a night that ends now must not mix with this one
        try:
            q = night.question()
        except (OSError, KeyError):      # the cortex is writing the next answer right now
            q = None
    ru = lambda t: LOOK.get(t, {}).get("ru", t)
    return dict(night.out, q=q, ru=[ru(t) for t in night.out["facts"]], qru=q and ru(q["text"]))


def aux() -> None:
    while True:
        f = AUX.get()
        try:
            f()
        except Exception as e:           # noqa: BLE001  (the memory works without the pictures)
            print(f"look failed: {e!r}", file=sys.stderr, flush=True)


# ---------- the memory, with an event at every step ----------
PROC = {"make_ec_codes.py": ("codes", "Текст превращается в код из 3601 клетки"), "gpu_night.py": ("night", "Ночь на GPU: полная модель мозга"),
        "join_nights.py": ("join", "Спайки всех ночей превращаются в веса"), "cortex_probe.py": ("probe", "Вопрос к коре без гиппокампа")}


def command(node: str, cmd: list) -> None:
    """The exact command line, for the page (paths inside the repository are shortened)."""
    emit("cmd", node=node, argv=[str(c).replace(f"{ROOT}/", "") for c in cmd], env=gpu_night.ENV if node == "night" else "")


class WebBackend(TinyHippoLiveBackend):
    def __init__(self, **kw) -> None:
        kw["night_cmd"] = (sys.executable, "llm/gpu_night.py")      # the bot's own command works only on the GPU box
        super().__init__(**kw)

    def _do(self, cmd: list, log: str, timeout: int = 1800) -> None:
        node, text = next(v for c in cmd[:3] for k, v in PROC.items() if str(c).endswith(k))
        if node == "join":
            edge("nfile", "join", "Спайки ночей читаются с диска")
        elif node == "probe":
            edge("learned", "probe", "Выученные веса читаются с диска")
        else:
            edge("back", node, text)
        if node == "night":
            a = [str(c) for c in cmd]
            self.order = [int(x) for x in a[a.index("--sleep-schedule") + 1].split(",")]
            edge("night", "lock", "Ждём свободный GPU на сервере")
        if node == "probe":
            edge("probe", "ecii", "Код включает клетки EC LII"); edge("ecii", "eclv", "EC LV отвечает по выученным связям")
        command(node, cmd)
        t = time.time()
        emit("proc", node=node, on=True, text=text)
        try:
            super()._do(cmd, log, timeout)
        except subprocess.TimeoutExpired:
            why = f"{node}: программа не закончила за {timeout // 60} мин"; print(why, file=sys.stderr, flush=True)
            raise RuntimeError(said(why)) from None
        except subprocess.CalledProcessError:       # say why, not which command
            full = (self.workdir / log).read_text(errors="ignore").strip()
            own = full.split("Traceback (most recent")[0].strip() if "CalledProcessError" in full[-600:] else full      # what the inner program printed itself
            why = (own or full or node).split("\n")[-1]; print(f"{node}: {why}", file=sys.stderr, flush=True)
            raise RuntimeError(said(why)) from None
        finally:
            emit("proc", node=node, on=False, text=text, secs=round(time.time() - t, 1))
        if node == "night":
            edge("night", "nfile", "Спайки коры пришли с GPU")
        elif node == "join":
            edge("join", "learned", "Новые веса записаны")
        else:
            edge(node, "back", {"codes": "Код готов", "probe": "Кора ответила"}[node])

    def _save(self, **new) -> None:
        super()._save(**new)
        edge("back", "state", "Места и ночи записаны в state.json")

    def taught(self) -> list:
        """The text that the last night taught in each place; the place may hold another fact since."""
        k = len(self.brain["nights"]); f = self.workdir / f"night{k}_facts.json"
        t = {m["slot"]: m["text"] for m in json.loads(f.read_text())["memories"]} if k and f.exists() else {}
        return [t.get(p) for p in range(self.n_slots)]

    def _codes(self, texts: list, tag: str) -> list:
        if tag == "question":            # /inside must not show the answer to the question before under the new one
            (self.workdir / "question_answer.h5").unlink(missing_ok=True)
        codes = super()._codes(texts, tag)
        if tag == "question":
            m = np.zeros(self.n_ec, bool); m[codes[0]] = True
            old = [json.loads(p.read_text()) for p in [self.workdir / f"night{len(self.brain['nights'])}_codes_by_place.json"] if p.exists()]
            emit("code", text=texts[0], who=self.taught(), cells=b64(np.packbits(m)), overlap=[int(m[c].sum()) if c else None for c in (old[0] if old else [])],
                 facts=[b64(np.packbits(np.isin(np.arange(self.n_ec), c))) if c else None for c in (old[0] if old else [])])
        return codes

    def scores(self, answer: Path, reference: Path, arm: str = "M") -> dict:
        s = super().scores(answer, reference, arm); is_open = [bool(m and m[0] == self.brain["slept"][p]) for p, m in enumerate(self.places)]
        cue = json.loads((self.workdir / "question_texts.json").read_text())["memories"][0]["text"]
        emit("scores", cue=cue, who=self.taught(), s=[s.get(p) for p in range(self.n_slots)], thr=self.min_score, open=is_open, k=self.k,
             back=sorted((p for p, v in s.items() if is_open[p] and v >= self.min_score), key=lambda p: -s[p])[:self.k])      # the places whose facts Claude gets: MemoryService.recall
        return s

    k = 3

    def recall(self, cue: str, k: int) -> list:
        self.k = k
        return super().recall(cue, k)


memory.BoxBackend = WebBackend


class WebChat(memory.Chat):
    def open(self) -> None:
        super().open()
        s = self.service
        remember, recall, forget, sleep = s.remember, s.recall, s.forget, s.sleep

        def tool(call: str) -> None:
            edge("claude", "agent", "Claude вызывает инструмент", call)
            edge("agent", "tools", "Вызов инструмента"); edge("tools", "serv", "Инструмент обращается к памяти")

        def back(res: str) -> None:
            edge("agent", "claude", "Результат уходит к Claude", res)

        def w_remember(text, importance=None, **kw):
            tool(f'remember("{text}", importance={importance})')
            edge("serv", "db", "Текст записывается в SQLite"); edge("serv", "back", "Факт занимает первое свободное место")
            mid = remember(text, importance=importance, **kw)
            emit("step", step="stored", text=text); want([text]); state(); back(f"stored as {mid}")
            return mid

        def w_recall(cue, k=3):
            tool(f'recall("{cue}")'); edge("serv", "back", "Память получает подсказку", cue)
            emit("step", step="cue", text=cue); want([cue], cells=False)
            hits = recall(cue, k)
            emit("step", step="hits", texts=[h.text for h in hits], nights=len(s.backend.brain["nights"]))
            edge("back", "serv", f"Выше порога, не больше {k}: {len(hits)}")
            if hits:
                edge("db", "serv", "По номерам находятся тексты")
            back("\n".join(f"({h.score:.3f}) {h.text}" for h in hits) or "no matching memories")
            return hits

        def w_forget(mid, claude=True):
            tool(f'forget("{mid}")') if claude else edge("loop", "serv", "Кнопка «Забыть» удаляет факт без Claude", mid)
            text = next((m[1] for m in s.backend.places if m and m[0] == mid), None)
            if text:
                edge("serv", "db", "Строка удаляется из SQLite"); edge("serv", "back", "Место освобождается, веса не меняются")
            ok = forget(mid)
            if ok:
                emit("step", step="forgot", text=text)
            else:
                edge("serv", "db", "Такого номера нет")
            state()
            if claude:
                back(f"forgot {mid}" if ok else f"no memory with id {mid}")
            return ok

        def w_sleep(n=1):
            edge("nights", "serv", "Очередь дошла до этой памяти"); edge("serv", "back", f"Ночь: {n} повторов на факт" + (" в среднем, важным больше" if CHAT.cfg["mode"] == "importance" else ""))
            sleep(n)

        def told(f, what):
            def g(*a, **kw):
                try:
                    return f(*a, **kw)
                except Exception:        # Claude gets the error itself; the page must not call it an empty answer
                    emit("step", step="failed", what=what); edge("back", "serv", "Не сработало: ошибка программы"); raise
            return g

        s.remember, s.recall, s.forget, s.sleep = told(w_remember, "save"), told(w_recall, "search"), told(w_forget, "save"), w_sleep


def state() -> None:
    try:
        emit("state", **snapshot())
    except Exception as e:               # noqa: BLE001  (the threads that call this must live)
        print(f"state failed: {e!r}", file=sys.stderr, flush=True)


def snapshot() -> dict:
    c, pos, service = CHAT, NIGHTS.position(CHAT), CHAT.service      # another thread may be opening the memory right now
    r = dict(public=bool(PUBLIC), cfg=c.cfg, ready=bool(c.ready and service), night=pos, queue=JOBS.qsize(), busy=BUSY.is_set(), demo=bool(DEMO_FACTS), left=pos is None and gpu_night.LEFT.exists())
    if r["ready"]:
        b = service.backend; k = len(b.brain["nights"]); trace = b.taught()
        r.update(groups=memory.SETTINGS[c.cfg["size"]]["groups"], model=memory.MODEL, seed=memory.SEED, nights=k, thr=b.min_score, rounds=c.rounds, minutes=memory.night_minutes(c.cfg["size"], max(2, sum(m is not None for m in b.places))),
                 places=[dict(id=m and m[0], text=m and m[1], imp=m and (m + [.5])[2], slept=bool(m and m[0] == b.brain["slept"][p]), trace=trace[p]) for p, m in enumerate(b.places)])
    return r


# ---------- what the user does (one after another in one worker thread) ----------
def say(text: str) -> None:
    c = CHAT
    emit("msg", who="me", text=text)
    if not take("talk"):
        return
    edge("tg", "loop", "Сообщение пришло на сервер")
    if not c.ready:
        return bot("need_setup")
    if NIGHTS.position(c) is not None:
        d, e = c.progress()
        return bot("asleep", p=round(100 * d / e) if e else 0)
    with c.lock:
        b = c.service.backend; before = {m[0] for m in b.places if m}
        edge("loop", "talk", "Ход разговора начат"); edge("talk", "agent", "Реплика добавлена в историю"); edge("agent", "claude", "Запрос к Claude")
        emit("proc", node="claude", on=True, text="Claude думает"); t = time.time()
        try:
            answer = c.agent.send(text)
        finally:
            emit("proc", node="claude", on=False, text="Ход Claude вместе с инструментами", secs=round(time.time() - t, 1))
        edge("claude", "agent", "Готовый ответ"); edge("loop", "tg", "Ответ отправлен")
        if answer:
            emit("msg", who="bot", text=answer, secs=round(time.time() - t, 1))
        for m in b.places:
            if m and m[0] not in before:
                bot("stored", text=m[1], imp=f" (важность {m[2]:.2f})" if c.cfg["mode"] == "importance" else "", k=sum(x is not None for x in b.places), n=b.n_slots)


def sleep() -> None:
    global WATCHER
    c = CHAT
    emit("msg", who="me", text="/sleep"); edge("tg", "loop", "Команда /sleep")
    if not c.ready:
        return bot("need_setup")
    if NIGHTS.position(c) is not None:
        return bot("sleep_already")
    k = sum(m is not None for m in c.service.backend.places)
    if k < 2:
        return bot("sleep_few", k=k)
    if not take("night"):
        return
    c.agent.new_session(); LAST.pop("night", None)
    c.service.backend.order = []; who = [m and m[1] for m in c.service.backend.places]
    edge("loop", "nights", "Ночь встаёт в очередь")
    NIGHTS.add(c)
    bot("sleep_start", k=k, r=c.rounds, e=k * c.rounds, m=memory.night_minutes(c.cfg["size"], k)); state()
    WATCHER += 1; threading.Thread(target=watch, args=(who, WATCHER), daemon=True).start()


STAGES = (("Simulating", "Ночь началась"), ("EC Layer V module", "Строится кора EC LV"), ("dentate gyrus module", "Строится зубчатая извилина, 144 тысячи клеток"),
          ("EC LII/III module", "Строится вход коры EC LII"), ("Wiring Schaffer", "Строятся связи CA3 → CA1"), ("Building hippocampal", "Строится гиппокамп"))


WATCHER = 0                       # which night's watch() is the present one
WATCH = threading.Lock()          # so that the last word about a night comes from night_done()


def watch(who: list, me: int) -> None:
    """While the night runs: the events done and the fact that is replayed now, from the log that comes back over ssh. who: the fact in each place."""
    c, last = CHAT, None
    while NIGHTS.position(c) is not None and me == WATCHER:
        time.sleep(1)
        if c.night_started is None:      # not started yet, or over and night_done() is at work
            continue
        b = c.service.backend; order = getattr(b, "order", [])
        f = b.workdir / f"night{len(b.brain['nights']) + 1}.log"
        try:
            d, e = c.progress(); log = f.read_text(errors="ignore") if order and f.exists() else ""
        except OSError as err:           # one failed read: try again in a second
            print(f"night log: {err!r}", file=sys.stderr, flush=True)
            continue
        stage = ("Кора учится и проверяет себя на 12 посторонних вопросах" if f.with_suffix(".h5").exists() else "Спайки сохраняются и копируются с GPU") if e and d >= e else next((v for k, v in STAGES if k in log), "Ждём GPU" if order else "Факты превращаются в коды")
        now = (d, e, stage)
        with WATCH:
            if now != last and c.night_started is not None and me == WATCHER:
                emit("night", d=d, e=e or len(order), stage=stage, order=order, who=who, started=c.night_started, on=True); last = now
    state()                              # the chat is free again


def night_done(c, err, secs: float) -> None:      # called from the night thread
    if err is not None:
        with WATCH:
            emit("night", d=0, e=0, stage="Ночь не удалась", order=[], on=False)
        bot("sleep_error", err=said(err)); return state()
    c.agent.new_session(); who = []
    try:                                 # only pictures: the night is over and learned, also when they fail
        who = c.service.backend.taught(); heat()
    except Exception as e:               # noqa: BLE001
        print(f"pictures of the night failed: {e!r}", file=sys.stderr, flush=True)
    with WATCH:
        emit("night", d=1, e=1, stage="Память проснулась", order=getattr(c.service.backend, "order", []), who=who, on=False)
    edge("loop", "tg", "Бот проснулся"); bot("awake", m=round(secs / 60)); state()


def heat() -> None:
    """The last night as it was: EC LV by home group and time per fact, and how far the weights moved."""
    b = CHAT.service.backend; k = len(b.brain["nights"])
    if not k:
        return
    if "cmdnight" not in LAST:            # after a restart or for the demo memory: the saved flags of the last night
        command("night", [*b.night_cmd, *b.brain["flags"]])
    with h5py.File(b.brain["nights"][-1]) as f, h5py.File(b.workdir / f"learned{k}.h5") as g:
        U, G = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_groups"]); y = np.asarray(f.attrs["epoch_pattern"][:U]); n = int(f["ec_lv"].attrs["n_cells"])
        t, s = f["ec_lv/spk_times"][:], f["ec_lv/spk_senders"][:].astype(int) - int(f["ec_lv"].attrs["gid_first"])
        e = (t // 500).astype(int); x = ((t - e * 500 - 300) // 5).astype(int); ok = (e < U) & (x >= 0) & (x < 32)
        H = np.zeros((b.n_slots, G, 32)); np.add.at(H, (y[e[ok]], s[ok] % G, x[ok]), 1)
        H /= np.maximum(np.bincount(y, minlength=b.n_slots), 1)[:, None, None] * (n / G)
        w = g["lii_lv/w_M"][:]
    with h5py.File(b.workdir / f"learned{k}.h5") as g:       # synapses from the cells of a fact to the group that answers it in sleep
        pre, post = g["lii_lv/pre_gid"][:], g["lii_lv/post_gid"][:]
    code = json.loads((b.workdir / f"night{k}_codes_by_place.json").read_text()); link = [None] * b.n_slots
    for p in np.unique(y):
        if code[p]:
            m = np.zeros(b.n_ec, bool); m[code[p]] = True; link[p] = round(float(w[m[pre] & (post % G == H[p, :, 6:10].sum(1).argmax())].mean()), 4)
    emit("heat", heat=b64(np.round(H / H.max() * 255)), max=round(float(H.max()), 3), groups=G, events=np.bincount(y, minlength=b.n_slots).tolist(),
         dev=round(float(np.abs(w - 1).mean()), 4), night=k, link=link, who=b.taught())


def setup(size: int, mode: str) -> None:
    c = CHAT
    if c.ready:
        return
    c.cfg.update(lang="ru", size=size, mode=mode); c.save(); edge("chat", "set", "Настройки записаны")
    edge("chat", "back", "Создаётся память"); c.open(); state()
    emit("msg", who="bot", key="ready", text=f"Память готова: {size} мест, режим «{T['ru']['mode_name_' + mode]}». Расскажите о себе или нажмите готовый факт.")


def open_look() -> None:
    """Names and pictures of everything that is in the memory or was forgotten."""
    if CHAT.service:
        want([t for p in snapshot()["places"] for t in (p["text"], p["trace"]) if t])


def tidy() -> None:
    """If the box could not be reached at the end of a night, its texts are still there: try again."""
    if gpu_night.LEFT.exists() and gpu_night.clean():
        state()


def tidy_loop() -> None:
    while True:
        try:
            tidy()
        except Exception as e:           # noqa: BLE001  (this thread must live)
            print(f"cleaning the box failed: {e!r}", file=sys.stderr, flush=True)
        time.sleep(600)


def demo_state() -> dict | None:
    """state.json of the demo memory if all its files are there and can be read, else None."""
    d = Path(f"{DEMO}.model")
    try:
        for f in ("night1.h5", "learned1.h5", "reference1_answer.h5"):
            h5py.File(d / f).close()
        json.loads((d / "night1_codes_by_place.json").read_text()); json.loads((d / "night1_facts.json").read_text())
        db = sqlite3.connect(f"file:{DEMO}?mode=ro", uri=True); ids = {r[0] for r in db.execute("SELECT id FROM memories")}; db.close()
        s = json.loads((d / "state.json").read_text())
        return s if ids == {m[0] for m in s["places"]} else None
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as e:
        print(f"no demo memory: {e!r}", file=sys.stderr, flush=True)
        return None


DEMO_FACTS = {m[1] for m in (demo_state() or {"places": []})["places"]}


def wipe() -> bool:
    global ERASED
    if NIGHTS.position(CHAT) is not None:
        bot("sleep_already"); return False
    with CHAT.lock:
        CHAT.reset()                 # deletes only out/web/live
    with LOOKING:                    # a comparison that ends now belongs to the old memory
        ERASED += 1; LAST.clear(); MSGS.clear(); LOG.clear(); STEPS.clear()
        for t in [t for t in LOOK if t not in DEMO_FACTS]:      # the texts go too, only the names of the demo facts stay
            del LOOK[t]
        keep("look.json", LOOK)
    threading.Thread(target=tidy, daemon=True).start()
    emit("clear"); edge("chat", "set", "Папка чата удалена целиком"); state()
    return True


def demo() -> None:
    """A copy of the 10-fact demo memory of WORKLOG §139, already slept one night."""
    src, dst, new, s = Path(f"{DEMO}.model"), CHAT.dir / "memory.db.model", memory.DATA / "demo_new", demo_state()
    if s is None:
        return emit("msg", who="bot", text="На этом сервере нет готовой памяти. Прежняя память на месте, можно начать с пустой.")
    if NIGHTS.position(CHAT) is not None:
        return bot("sleep_already")
    shutil.rmtree(new, ignore_errors=True); new.mkdir(parents=True)      # the copy first: if it fails, the present memory stays
    for p in src.iterdir():
        if p.name.startswith(("night1", "learned1", "reference1")):
            shutil.copy(p, new / p.name)
    shutil.copy(DEMO, new / "memory.db")
    s["brain"]["nights"] = [str(dst / "night1.h5")]
    s["brain"]["flags"] = [str(dst / Path(x).name) if ".db.model/" in x else x for x in s["brain"]["flags"]]
    (new / "state.json").write_text(json.dumps(s, ensure_ascii=False))
    if not wipe():
        return shutil.rmtree(new)
    (new / "memory.db").rename(CHAT.dir / "memory.db"); new.rename(dst)
    CHAT.cfg.update(lang="ru", size=10, mode="equal"); CHAT.save(); CHAT.open(); state(); heat(); open_look()
    emit("msg", who="bot", key="demo", text="Загружена демо-память: 10 фактов, одна ночь уже прошла. Можно сразу спрашивать, забывать и отправлять на сон.")


def new() -> None:
    CHAT.agent and CHAT.agent.new_session(); bot("new")


def drop(mid: str) -> None:
    c = CHAT
    if not c.ready or NIGHTS.position(c) is not None:
        return bot("sleep_already")
    with c.lock:
        text = next((m[1] for m in c.service.backend.places if m and m[0] == mid), None)
        if text:
            emit("msg", who="me", key="drop", args=dict(text=text), text=f"Забыть: {text}")
        if text and c.service.forget(mid, claude=False):
            c.agent.new_session()            # the fact is in the conversation too, and Claude was not told that it is forgotten
            emit("msg", who="bot", key="dropped", args=dict(text=text), text=f"Забыто: «{text.rstrip('.')}». Память больше его не назовёт, след в весах коры остался. Разговор начат заново, чтобы Claude не взял факт из переписки.")


def pair(f, p: dict) -> None:
    era = ERASED
    if take("talk"):
        AUX.put(lambda: f(era, str(p["a"])[:200], str(p["b"])[:200]))


DO = {"say": lambda p: [say(str(t)[:500 if PUBLIC else 2000]) for t in p["texts"][:20]], "sleep": lambda p: sleep(), "new": lambda p: new(), "reset": lambda p: wipe(), "demo": lambda p: demo(), "compare": lambda p: pair(compare, p), "signal": lambda p: pair(signal, p),
      "forget": lambda p: drop(str(p["id"])), "setup": lambda p: setup(int(p["size"]), p["mode"]) if int(p["size"]) in memory.SIZES and p["mode"] in ("equal", "importance") else None}
JOBS: queue.Queue = queue.Queue()
BUSY = threading.Event()


def work() -> None:
    while True:
        name, p = JOBS.get()
        BUSY.set(); state()              # neither state() nor bot() may end this thread: it does all that visitors ask for
        try:
            DO[name](p)
        except Exception as e:           # noqa: BLE001  (shown on the page)
            print(f"{name} failed: {e!r}", file=sys.stderr, flush=True); bot("error", err=said(e))
        BUSY.clear(); state()


# ---------- HTTP ----------
def fine(name: str, p) -> bool:
    """Is this body complete? A broken one must not end as an error in the chat of all."""
    s = lambda *keys: all(isinstance(p.get(k), str) for k in keys)
    return isinstance(p, dict) and {"say": lambda: isinstance(p.get("texts"), list), "compare": lambda: s("a", "b"), "signal": lambda: s("a", "b"), "forget": lambda: s("id"),
                                    "setup": lambda: p.get("size") in memory.SIZES and s("mode")}.get(name, lambda: True)()


class Web(BaseHTTPRequestHandler):
    FILES = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css"),
             "/inside": ("inside.html", "text/html"), "/inside.js": ("inside.js", "text/javascript"), "/brain.js": ("brain.js", "text/javascript"),
             "/tech": ("tech.html", "text/html"), "/tech.js": ("tech.js", "text/javascript"), "/tech_live.js": ("tech_live.js", "text/javascript"), "/data.js": ("data.js", "text/javascript")}

    def ours(self) -> bool:
        """Only this page may talk to the server: another site open in the browser must not spend the Claude key or the GPU."""
        host = self.headers.get("Host", "")
        if PUBLIC:
            return host == PUBLIC and self.headers.get("Origin", f"https://{host}") == f"https://{host}"
        return host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}") and self.headers.get("Origin", f"http://{host}") == f"http://{host}"

    def reply(self, code: int, body: bytes = b"", kind: str = "application/json") -> None:
        self.send_response(code); self.send_header("Content-Type", kind + "; charset=utf-8"); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self) -> None:
        if not self.ours():
            return self.reply(403)
        if self.path == "/events":
            return self.events() if len(CLIENTS) < 200 else self.reply(503)
        if self.path == "/brain.json":
            return self.reply(200, json.dumps(inside(), ensure_ascii=False).encode())
        if self.path not in self.FILES:
            return self.reply(404)
        name, kind = self.FILES[self.path]
        self.reply(200, (HERE / name).read_bytes(), kind)

    def events(self) -> None:
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers()
        self.connection.settimeout(60)   # a browser that stopped reading is dropped
        q: queue.Queue = queue.Queue(maxsize=3000); q.lost = False; CLIENTS.append(q)
        try:
            self.push({"kind": "hello", "state": snapshot(), "msgs": MSGS[-100:], "log": LOG[-40:], "steps": list(STEPS), "look": LOOK, "last": list(LAST.values())})
            while not q.lost:
                try:
                    self.push(q.get(timeout=15))
                except queue.Empty:
                    self.wfile.write(b": ping\n\n"); self.wfile.flush()
        except OSError:
            pass
        finally:
            CLIENTS.remove(q)

    def push(self, e: dict) -> None:
        self.wfile.write(f"data: {json.dumps(e, ensure_ascii=False)}\n\n".encode()); self.wfile.flush()

    def do_POST(self) -> None:
        name = self.path.removeprefix("/api/")
        if not self.ours() or self.headers.get("Content-Type") != "application/json" or name not in DO:
            return self.reply(403)
        size = self.headers.get("Content-Length", "0")
        if not size.isdigit() or int(size) > 50000 or JOBS.qsize() > 50:
            return self.reply(503)
        try:
            p = json.loads(self.rfile.read(int(size)) or b"{}")
        except ValueError:
            p = None
        if not fine(name, p):
            return self.reply(400)
        JOBS.put((name, p))
        self.reply(202, b"{}")

    def log_message(self, *a) -> None:
        pass


NIGHTS = memory.Nights(night_done)
CHAT = WebChat("live")

if __name__ == "__main__":
    open_used()
    try:
        LOOK.update(json.loads((memory.DATA / "look.json").read_text()))
    except (OSError, ValueError):        # no file yet or a damaged one: the names are asked again
        pass
    for d in memory.DATA.glob("look[0-9]*"):      # an older version kept texts here
        shutil.rmtree(d)
    shutil.rmtree(memory.DATA / "demo_new", ignore_errors=True)
    if CHAT.ready:
        try:
            heat()
        except Exception as e:           # noqa: BLE001  (only a picture)
            print(f"pictures of the night failed: {e!r}", file=sys.stderr, flush=True)
        open_look()
    for run in (work, aux, aux, tidy_loop):      # two helpers: names and cells of a text come at the same time
        threading.Thread(target=run, daemon=True).start()
    print(f"http://127.0.0.1:{PORT}" + (f" for https://{PUBLIC}" if PUBLIC else ""), flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Web).serve_forever()
