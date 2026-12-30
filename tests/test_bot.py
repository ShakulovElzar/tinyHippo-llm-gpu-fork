"""The Telegram bot: one action per chat at a time, and never a wait on the event loop that serves all chats."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("telegram")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tg_bot"))
import bot  # noqa: E402
import memory  # noqa: E402


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A chat with two stored facts, a Claude that answers when `go` is set, and a night that ends when `morning` is set."""
    monkeypatch.setattr(memory, "DATA", tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    c = memory.Chat(1)
    c.cfg.update(lang="en", size=6, mode="equal")
    c.open()
    c.service.remember("One."), c.service.remember("Two.")
    c.go, c.morning, c.said = threading.Event(), threading.Event(), []

    def answer(text):
        c.agent.messages.append({"role": "user", "content": text})
        c.go.wait(10)
        return "answer"

    c.agent.send = answer
    c.service.sleep = lambda rounds: c.morning.wait(10)

    async def message(chat_id, text, **kw):
        c.said.append(text)
        return NS(edit_text=message)

    async def action(*a):
        pass

    monkeypatch.setattr(bot, "APP", NS(bot=NS(send_message=message, send_chat_action=action)))
    monkeypatch.setitem(bot.CHATS, 1, c)
    yield c
    c.go.set(), c.morning.set()


def update(text=None, data=None):
    async def answer():
        pass
    return NS(effective_chat=NS(id=1), effective_user=NS(language_code="en"), message=NS(text=text), callback_query=NS(answer=answer, data=data))


def key(k):
    return bot.T["en"][k].split("{")[0]


def test_nothing_starts_while_claude_answers(chat):
    async def run():
        bot.LOOP = asyncio.get_running_loop()
        turn = asyncio.create_task(bot.on_text(update("hello"), None))
        while not chat.lock.locked():
            await asyncio.sleep(.01)
        t = time.time()
        await bot.cmd_sleep(update(), None)
        await bot.cmd_new(update(), None)
        await bot.on_button(update(data="reset:yes"), None)
        assert time.time() - t < 1                          # the loop never waited for the answer
        assert chat.said.count(bot.T["en"]["busy"]) == 3
        assert chat.dir.exists() and chat.agent.messages and bot.NIGHTS.position(chat) is None
        chat.go.set()
        await turn
        assert "answer" in chat.said

    asyncio.run(run())


def test_a_message_that_waited_does_not_run_inside_the_night(chat):
    async def run():
        bot.LOOP = asyncio.get_running_loop()
        await bot.cmd_sleep(update(), None)
        assert bot.NIGHTS.position(chat) is not None
        answer, foot, _ = await asyncio.to_thread(bot.talk, chat, "late")
        assert answer == "" and foot[0].startswith(key("asleep")) and not chat.agent.messages
        await bot.on_button(update(data="reset:yes"), None)
        assert chat.said[-1] == bot.T["en"]["sleep_already"] and chat.dir.exists()
        chat.morning.set()
        while bot.NIGHTS.position(chat) is not None:
            await asyncio.sleep(.02)
        await asyncio.sleep(.1)
        assert any(s.startswith(key("awake")) for s in chat.said)
        chat.go.set()
        await bot.on_text(update("Good morning"), None)
        assert "answer" in chat.said
        await bot.on_button(update(data="reset:yes"), None)
        assert bot.T["en"]["reset_done"] in chat.said and chat.service is None

    asyncio.run(run())


def test_question_to_the_cortex_has_a_time_limit(chat):
    seen = []
    chat.service.backend._run = lambda cmd, **kw: seen.append((cmd, kw["timeout"]))
    chat.service.backend._do([sys.executable, "cortex_probe.py", "x"], "x.log")
    cmd, limit = seen[0]
    assert cmd[:3] == ["flock", "-w", "3600"] and "timeout" in cmd and limit > 3600
