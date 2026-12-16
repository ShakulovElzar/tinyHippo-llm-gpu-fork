#!/usr/bin/env python3
"""End-to-end test of the bot without Telegram: a fake Telegram API records what the bot sends; Claude and the model are real.
Runs the whole path: /start -> language -> 6 facts -> mode -> facts told -> /facts -> /sleep (a real night on the GPU) -> progress ->
awake -> a known and an unknown question -> /status -> /reset. Data in out/tg_selftest/. usage: selftest.py [--quick] (no night)"""
import asyncio
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memory  # noqa: E402

memory.DATA = memory.ROOT / "out/tg_selftest"
import bot  # noqa: E402

SENT = []


class FakeMsg:
    def __init__(self, text):
        self.text = text

    async def edit_text(self, text, **kw):
        show("EDIT", text)


class FakeBot:
    async def send_message(self, chat_id, text, **kw):
        show("BOT", text); return FakeMsg(text)

    async def send_chat_action(self, *a, **kw):
        pass


def show(kind, text):
    SENT.append((kind, text))
    print(f"\n[{kind}] {re.sub('<[^>]+>', '', text)}", flush=True)


def upd(text=None, data=None):
    async def answer():
        pass
    return NS(effective_chat=NS(id=1), effective_user=NS(language_code="ru"), message=NS(text=text),
              callback_query=NS(data=data, answer=answer) if data else None)


async def user(text):
    print(f"\n[USER] {text}", flush=True)
    if text.startswith("/"):
        await getattr(bot, "cmd_" + text[1:].split()[0])(upd(text), None)
    else:
        await bot.on_text(upd(text), None)


async def press(data):
    print(f"\n[BUTTON] {data}", flush=True)
    await bot.on_button(upd(data=data), None)


async def main(quick):
    bot.APP, bot.LOOP = NS(bot=FakeBot()), asyncio.get_running_loop()
    if (memory.DATA / "1").exists():
        import shutil; shutil.rmtree(memory.DATA / "1")
    await user("/start"); await press("lang:ru"); await press("size:6"); await press("mode:equal")
    for t in ["Привет! Я недавно переехал в Лиссабон.", "У меня аллергия на пенициллин, имей в виду.", "Моя собака Бруно ест только корм с лососем."]:
        await user(t)
    await user("/facts"); await user("/status")
    if quick:
        return
    n = len(SENT); t0 = time.time()
    await user("/sleep")
    while not any(k == "BOT" and "Проснулся" in s or "не удался" in s for k, s in SENT[n:]):
        await asyncio.sleep(10)
        if time.time() - t0 > 3600:
            sys.exit("night did not finish in 60 min")
    for t in ["Врач хочет выписать мне антибиотики. Что ему сказать?", "Как зовут моего брата?"]:
        await user(t)
    await user("/debug"); await user("Что мне купить для Бруно?")
    await user("/status"); await user("/reset"); await press("reset:yes")
    print("\nSELFTEST DONE", flush=True)


asyncio.run(main("--quick" in sys.argv))
