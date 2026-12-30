#!/usr/bin/env python3
"""Telegram bot: Claude with the spiking hippocampus memory, run on the GPU box. See tg_bot/README.md.
Token: ~/.config/tinyhippo/tg_token; Anthropic key: ~/.config/tinyhippo/anthropic_key (or ANTHROPIC_API_KEY)."""
from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import sys
import time
from pathlib import Path

from telegram import InlineKeyboardButton as Btn, InlineKeyboardMarkup as Kb, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory import SETTINGS, SIZES, Chat, Nights, night_minutes  # noqa: E402
from texts import T  # noqa: E402

CONF = Path.home() / ".config/tinyhippo"
os.environ.setdefault("ANTHROPIC_API_KEY", (CONF / "anthropic_key").read_text().strip() if (CONF / "anthropic_key").exists() else "")
logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("tg_bot")

CHATS: dict[int, Chat] = {}
LOOP: asyncio.AbstractEventLoop | None = None
APP: Application | None = None


def chat_of(update: Update) -> Chat:
    cid = update.effective_chat.id
    if cid not in CHATS:
        CHATS[cid] = Chat(cid)
    c = CHATS[cid]
    if c.cfg["lang"] is None and update.effective_user:
        c.cfg["lang"] = "ru" if (update.effective_user.language_code or "").startswith("ru") else "en"
        c.save()
    return c


def tr(c: Chat, key: str, **kw) -> str:
    return T[c.cfg["lang"] or "en"][key].format(**kw)


async def send(c: Chat, text: str, kb=None):
    return await APP.bot.send_message(c.id, text, parse_mode=ParseMode.HTML, reply_markup=kb, disable_web_page_preview=True)


async def send_plain(c: Chat, text: str) -> None:
    """Claude's answer: **bold** becomes <b>, everything else is escaped."""
    for i in range(0, len(text), 4000):                 # Telegram limit 4096
        part = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(text[i:i + 4000]))
        await APP.bot.send_message(c.id, part, parse_mode=ParseMode.HTML)


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def nights_done(c: Chat, err, secs: float) -> None:   # called from the night thread; the chat still counts as asleep here
    if err is None:
        c.agent.new_session()
    asyncio.run_coroutine_threadsafe(after_night(c, err, secs), LOOP)


NIGHTS = Nights(nights_done)


# ---------- setup ----------
async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    await send(c, tr(c, "pick_lang"), Kb([[Btn("Русский", callback_data="lang:ru"), Btn("English", callback_data="lang:en")]]))


async def cmd_lang(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await cmd_start(update, ctx)


async def welcome(c: Chat) -> None:
    await send(c, tr(c, "welcome"))
    await send(c, tr(c, "expect"))
    if c.ready:
        await send(c, tr(c, "help"))
    else:
        await send(c, tr(c, "pick_size"), size_kb(c))


def size_kb(c: Chat) -> Kb:
    return Kb([[Btn(tr(c, f"size_{n}", m=night_minutes(n)), callback_data=f"size:{n}")] for n in SIZES])


async def on_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    await q.answer()
    c = chat_of(update)
    kind, _, val = q.data.partition(":")
    if kind == "lang":
        c.cfg["lang"] = val; c.save()
        await welcome(c)
    elif kind == "size" and not c.ready:
        c.cfg["size"] = int(val); c.save()
        await send(c, tr(c, "pick_mode"), Kb([[Btn(tr(c, "mode_equal"), callback_data="mode:equal")],
                                             [Btn(tr(c, "mode_importance"), callback_data="mode:importance")]]))
    elif kind == "mode" and c.cfg["size"] and not c.ready:
        c.cfg["mode"] = val; c.save()
        await asyncio.to_thread(locked, c, c.open)
        s = SETTINGS[c.cfg["size"]]
        await send(c, tr(c, "ready", n=c.cfg["size"], mode=tr(c, f"mode_name_{val}"), help=tr(c, "help"), src=s["src"], g=s["groups"], r=f"{s['rounds']}{tr(c, 'mean') if val == 'importance' else ''}", thr=f"{s['thr']:.3f}"))
    elif kind == "reset":
        if val == "yes":
            if not c.lock.acquire(blocking=False):      # never wait here: this thread serves all chats
                await send(c, tr(c, "busy")); return
            try:
                asleep = NIGHTS.position(c) is not None
                if not asleep:
                    await asyncio.to_thread(c.reset)
            finally:
                c.lock.release()
            if asleep:
                await send(c, tr(c, "sleep_already")); return
            await send(c, tr(c, "reset_done"))
            await send(c, tr(c, "pick_size"), size_kb(c))
        else:
            await send(c, tr(c, "reset_cancel"))


# ---------- talk ----------
def locked(c: Chat, f) -> None:
    with c.lock:
        f()


def talk(c: Chat, text: str) -> tuple[str, list[str], float]:
    """Runs in a worker thread: one turn of Claude; returns the answer, footer lines (HTML) and seconds."""
    with c.lock:
        if NIGHTS.position(c) is not None:       # /sleep came while this message waited for the one before
            return "", [tr(c, "asleep", p=percent(c))], 0.0
        t, b = time.time(), c.service.backend
        before = {m[0] for m in b.places if m}
        n_msg = len(c.agent.messages)
        answer = c.agent.send(text)
        foot = []
        for m in b.places:
            if m and m[0] not in before:
                imp = tr(c, "imp", v=f"{(m + [0.5])[2]:.2f}") if c.cfg["mode"] == "importance" else ""
                foot.append(tr(c, "stored", text=esc(m[1]), imp=imp, k=sum(x is not None for x in b.places), n=b.n_slots))
        recalled, names = False, {}
        for m in c.agent.messages[n_msg + 1:]:
            for part in m["content"] if isinstance(m["content"], list) else []:
                get = (lambda k: part.get(k)) if isinstance(part, dict) else (lambda k: getattr(part, k, None))
                if get("type") == "tool_use":
                    names[get("id")] = get("name")
                if get("type") != "tool_result" or names.get(get("tool_use_id")) != "recall":
                    continue
                r = get("content"); r = r if isinstance(r, str) else "".join(x["text"] for x in r)
                if r is not None:
                    recalled = True
                    if c.cfg["debug"]:
                        hits = [ln for ln in r.splitlines() if ln.startswith("[")]
                        foot += [tr(c, "cortex_hit", text=esc(h.split(") ", 1)[1]), s=float(h.split("score ")[1].split(")")[0]),
                                    thr=c.service.min_score) for h in hits] or [tr(c, "cortex_none", thr=c.service.min_score)]
        if None not in b.places and len(before) < b.n_slots:
            foot.append(tr(c, "full", n=b.n_slots))
        waiting = b.not_slept()
        if recalled and waiting:
            foot.append(tr(c, "not_slept", k=waiting))
        if recalled and c.cfg["debug"]:
            foot.append(tr(c, "took", s=time.time() - t))
        return answer, list(dict.fromkeys(foot)), time.time() - t   # two recalls with the same hit show it once


async def typing(c: Chat, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            await APP.bot.send_chat_action(c.id, ChatAction.TYPING)
        except Exception:   # noqa: BLE001
            pass
        try:
            await asyncio.wait_for(stop.wait(), 4.5)
        except asyncio.TimeoutError:
            pass


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    if not c.ready:
        await send(c, tr(c, "need_setup")); return
    if NIGHTS.position(c) is not None:
        await send(c, tr(c, "asleep", p=percent(c))); return
    if c.slept() and NIGHTS.current is not None:
        await send(c, tr(c, "gpu_busy", m=NIGHTS.wait_minutes(1)))
    stop = asyncio.Event(); task = asyncio.create_task(typing(c, stop))
    try:
        answer, foot, _ = await asyncio.to_thread(talk, c, update.message.text)
    except Exception as e:    # noqa: BLE001
        log.exception("talk failed in chat %s", c.id)
        answer, foot = "", [tr(c, "error", err=esc(str(e))[:300])]
    finally:
        stop.set(); await task
    if answer:
        await send_plain(c, answer)
    if foot:
        await send(c, "\n".join(foot))


# ---------- sleep ----------
def percent(c: Chat) -> int:
    d, e = c.progress()
    return round(100 * d / e) if e else 0


async def cmd_sleep(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    if not c.service:
        await send(c, tr(c, "need_setup")); return
    if not c.lock.acquire(blocking=False):       # Claude still answers and may store a fact right now
        await send(c, tr(c, "busy")); return
    try:
        k, pos = sum(m is not None for m in c.service.backend.places), None
        asleep = NIGHTS.position(c) is not None
        if not asleep and k >= 2:
            c.agent.new_session()
            pos = NIGHTS.add(c)
    finally:
        c.lock.release()
    if asleep:
        await send(c, tr(c, "sleep_already")); return
    if k < 2:
        await send(c, tr(c, "sleep_few", k=k)); return
    again = c.slept()
    if again:
        await send(c, tr(c, "sleep_again", n=len(c.service.backend.brain["nights"]) + 1, new=c.service.backend.not_slept()))
    await send(c, tr(c, "sleep_start", k=k, r=c.rounds, e=k * c.rounds, m=night_minutes(c.cfg["size"], k)))
    if pos:
        await send(c, tr(c, "sleep_queue", pos=pos, m=NIGHTS.wait_minutes(pos)))
    msg = await send(c, tr(c, "progress_wait"))
    asyncio.create_task(show_progress(c, msg))


async def show_progress(c: Chat, msg) -> None:
    last = None
    while NIGHTS.position(c) is not None:
        await asyncio.sleep(60)
        d, e = c.progress()
        if not e:
            text = tr(c, "progress_wait")
        elif d >= e:
            text = tr(c, "progress_end")
        else:
            left = (e - d) * (time.time() - c.night_started) / max(d, 1) / 60 if c.night_started and d else night_minutes(c.cfg["size"])
            text = tr(c, "progress", p=round(100 * d / e), d=d, e=e, m=max(1, round(left)))
        if text != last and NIGHTS.position(c) is not None:
            try:
                await msg.edit_text(text, parse_mode=ParseMode.HTML)
                last = text
            except BadRequest:
                pass


async def after_night(c: Chat, err, secs: float) -> None:
    if err is not None:
        log.error("night failed in chat %s: %r", c.id, err)
        await send(c, tr(c, "sleep_error", err=esc(str(err))[:300]))
        return
    await send(c, tr(c, "awake", m=round(secs / 60)))
    await send(c, tr(c, "tip_more_sleep"))


# ---------- other commands ----------
async def cmd_facts(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    if not c.service:
        await send(c, tr(c, "need_setup")); return
    f = c.facts()
    if not f:
        await send(c, tr(c, "facts_empty")); return
    s = sum(x[2] for x in f)
    lines = [tr(c, "facts_head", k=len(f), n=c.cfg["size"], s=s, w=len(f) - s)]
    lines += [f"{i}. {'✅' if ok else '⏳'} {esc(text)}" + (f" ({imp:.2f})" if c.cfg["mode"] == "importance" else "")
              for i, (text, imp, ok) in enumerate(f, 1)]
    await send(c, "\n".join(lines) + tr(c, "facts_note"))


async def cmd_status(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    pos = NIGHTS.position(c)
    if pos == 0:
        await send(c, tr(c, "status_sleep", p=percent(c)))
    elif pos:
        await send(c, tr(c, "status_queue", pos=pos, m=NIGHTS.wait_minutes(pos)))
    else:
        f = c.facts() if c.service else []
        q = len(NIGHTS.queue) + (NIGHTS.current is not None)
        await send(c, tr(c, "status_free", k=len(f), n=c.cfg["size"] or "–", s=sum(x[2] for x in f),
                         gpu=tr(c, "gpu_taken", q=q) if q else tr(c, "gpu_free")))


async def cmd_new(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    if not c.lock.acquire(blocking=False):
        await send(c, tr(c, "busy")); return
    try:
        if c.agent:
            c.agent.new_session()
    finally:
        c.lock.release()
    await send(c, tr(c, "new"))


async def cmd_debug(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    c.cfg["debug"] = not c.cfg["debug"]; c.save()
    await send(c, tr(c, "debug_on" if c.cfg["debug"] else "debug_off"))


async def cmd_reset(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    await send(c, tr(c, "reset_ask"), Kb([[Btn(tr(c, "btn_yes"), callback_data="reset:yes"), Btn(tr(c, "btn_no"), callback_data="reset:no")]]))


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    c = chat_of(update)
    await send(c, tr(c, "help"))


async def post_init(app: Application) -> None:
    global LOOP
    LOOP = asyncio.get_running_loop()
    await app.bot.set_my_commands([("start", "start / language"), ("sleep", "start the night"), ("facts", "notebook"),
                                   ("new", "new conversation"), ("status", "sleep and queue"), ("debug", "show the cortex answer"),
                                   ("reset", "wipe the memory"), ("lang", "language"), ("help", "help")])


def main() -> None:
    global APP
    token = (CONF / "tg_token").read_text().strip()
    APP = Application.builder().token(token).post_init(post_init).concurrent_updates(True).build()
    for name, fn in (("start", cmd_start), ("lang", cmd_lang), ("sleep", cmd_sleep), ("facts", cmd_facts), ("status", cmd_status),
                     ("new", cmd_new), ("debug", cmd_debug), ("reset", cmd_reset), ("help", cmd_help)):
        APP.add_handler(CommandHandler(name, fn))
    APP.add_handler(CallbackQueryHandler(on_button))
    APP.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    log.info("bot started")
    APP.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
