# Telegram bot: Claude with the spiking hippocampus memory

The bot runs on the GPU box (switched off since 2026-12-28; the copy of the code there is older than this repository). Each chat gets its own memory: Claude stores facts with `remember`, `/sleep` runs one night of the
12% model on NEST GPU (8 rounds for 6 and 10 facts, §116; 16 rounds for 12 facts, §138), and after it every question goes to the cortex alone
(`recall` → question code → EC LII → EC LV, no hippocampus). Texts in Russian and English (`tg_bot/texts.py`).

## Limits (from the tests)
- 6, 10 or 12 facts per chat; after another night facts that are replayed again are recalled better (§110). The right fact comes first in 84% of the questions with 12 facts (§138),
  in about 90% with 10 (§122, 8 rounds). These numbers have no "do not remember" threshold and the questions were read together.
- The "do not remember" threshold per size (6: 0.0227, 10: 0.044, 12: 0.0385) comes from the §113 rule on the demo memory of that size, so on the
  same facts as the demos, with fact-style cues (§139, `analysis/calib_live.py`); not yet checked on other facts or seeds. Claude writes cues as fact-style sentences (`llm.agent.LIVE_CUES`).
- A night took 7 / 11 / 26 min for 6 / 10 / 12 facts (measured, §139); one night at a time on the box (`~/gpu.lock`), others wait in a queue.
- Every wait has a limit: an hour for the GPU lock, an hour for the simulation, 30 min for each other program, 3 min for each try of a request to Claude. After it the chat gets an error and goes on.
- One action per chat at a time: while Claude answers, `/sleep`, `/new` and the reset are refused with "busy".
- Many nights of one memory: 110 nights were joined in a test (37 s). Every earlier night costs about 50 MB of memory (RAM) while a night is finished and 0.1 s per question.
- An answer takes 20–60 s; while a night runs, questions of other chats wait for the GPU.
- Facts and cues are stored in English (`all-MiniLM-L6-v2`); Claude answers in the user's language.

## Files
- `bot.py`: Telegram handlers (python-telegram-bot 21+), progress of the night, footers ("saved 4 of 12", cortex answer with `/debug`).
- `memory.py`: one memory per chat (`out/tg/CHAT_ID/`), the night queue, `BoxBackend` (questions on NEST GPU under the lock).
- `night_box.py`: a night on the box itself (as `llm/gpu_night.py`, without ssh).
- `texts.py`: all messages.

- `viz/`: live web page of the same memory (below).

## Live web page (without Telegram)
`.venv/bin/python tg_bot/viz/server.py [PORT]`. Only this computer can open it (for the public mode see the end of this section). It runs the same `memory.py`, Claude and model.
- http://127.0.0.1:8377: the simple page for anyone. A chat; next to it a step-by-step story of the last message (note, active cells, signals to the cortex, who reached
  the line, answer; for a night: which fact is replayed now, how much the links grew); a shelf of facts (learned, waiting for sleep, forgotten); chapters to try by hand.
  Three levels of detail: "Просто", "Подробнее", "Как учёному". The numbers are real; line widths and the order of cells on the map are only drawing.
- http://127.0.0.1:8377/inside: the memory from the inside, real records only. How a phrase becomes a code step by step (type two phrases, see which cells switch); a slow movie of the
  spikes of one replay (DG, CA3, CA1, EC LII, EC LV) or of the last question; one EC LV cell with its 200 inputs; all weights after every replay; the four cases of forgetting (WORKLOG §149).
  It shows the last night of the live memory, before the first night the demo (`viz/brain.js`, works without the server). `viz/brain_data.py` builds both; `llm/night_sample.py` takes the
  spike sample of all regions on the GPU box after every night (`nightN_brain.h5`). Nights from before 2026-12-28 have only the cortex. The page shows at most the last three nights.
- http://127.0.0.1:8377/tech: the page for engineers. Architecture, every step on the map, exact flags of every run, how forgetting is built.

Nights go to the GPU box through `llm/gpu_night.py` (they wait for `~/gpu.lock`), questions run on the CPU of the server (about 15 s per search). One memory, in `out/web/live/`; it
survives a restart, the chat history does not. Russian names of the facts and the suggested questions come from a small Claude model (`claude-haiku-5-5`), only for display. Key:
`~/.config/tinyhippo/anthropic_key`.
`viz/data.js` (demo of §139) is built by `viz/make_data.py`.

Public mode: `server.py --public HOST`. HOST is the name in the address; a tunnel with https must pass it to 127.0.0.1:8377 (for example `sudo tailscale funnel --bg 8377`).
All visitors share one memory and one chat and see every step at the same time; anybody can erase it. `LIMIT` in `server.py` caps messages and nights per 24 hours for all visitors together
(`out/web/used.json` keeps the counters over a restart). Compared phrases go to all visitors too.
Erase everything removes the texts from the server; a night leaves nothing on the GPU box (`TINYHIPPO_NIGHT_ERASE`, set by `server.py`). If the box cannot be reached at the end, the server
remembers it in `out/gpu_box_left.txt` and tries again every 10 min, at "Erase everything", at the next night and after a restart; the pages say so until it is done.
What was sent to Claude stays with Anthropic under its rules. A night fails after an hour of waiting for the GPU or an hour of simulation, and the chat goes on. Nights need an ssh name `tinyhippo-gpu` (or `TINYHIPPO_GPU_HOST`) on the machine of the server.
Start on a server, so that it stays after logout (from the repository folder), and stop it by its PID only:
```
perl -MPOSIX -e 'POSIX::setsid() or die; exec @ARGV' .venv/bin/python tg_bot/viz/server.py --public HOST > out/site.log 2>&1 < /dev/null & echo $! > out/site.pid
kill "$(cat out/site.pid)"
```

## Setup on the box (once)
```bash
cd ~/th-104                                     # copy of this repository
# two venvs: the system numpy (1.21) is needed by NEST GPU and scipy, sentence-transformers pulls numpy 2
python3 -m venv --system-site-packages out/bot_venv   # the bot, the sim and the cortex questions: sees NEST GPU, numpy, h5py of the system
out/bot_venv/bin/pip install -r tg_bot/requirements.txt
python3 -m venv out/emb_venv                          # fact codes only (analysis/make_ec_codes.py), isolated
out/emb_venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu && out/emb_venv/bin/pip install sentence-transformers
# no ensurepip on the box: create with --without-pip, then run get-pip.py with the venv python
mkdir -p ~/.config/tinyhippo && chmod 700 ~/.config/tinyhippo
# put the bot token in ~/.config/tinyhippo/tg_token and the Anthropic key in ~/.config/tinyhippo/anthropic_key (chmod 600)
```

## Start and stop
```bash
cd ~/th-104 && perl -MPOSIX -e 'POSIX::setsid() or die; exec @ARGV' out/bot_venv/bin/python -u tg_bot/bot.py > out/tg_bot.log 2>&1 < /dev/null &
echo $! > out/tg_bot.pid                        # stop: kill $(cat out/tg_bot.pid)
```
Data of the chats: `out/tg/`; log: `out/tg_bot.log`.

## Run it yourself
Any machine with NEST and the repository can run the same memory without Telegram:
`python -m llm.agent --backend tinyhippo-live --scale 12 --db out/my_memory.db` (nights go to the GPU box through `llm/gpu_night.py`),
or `llm/bench/live_talk12.py` for the scripted 12-fact demo (`llm/bench/DEMO.md`).
