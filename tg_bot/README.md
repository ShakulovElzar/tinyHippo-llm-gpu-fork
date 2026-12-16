# Telegram bot: Claude with the spiking hippocampus memory

The bot runs on the GPU box. Each chat gets its own memory: Claude stores facts with `remember`, `/sleep` runs one night of the
12% model on NEST GPU (8 rounds for 6 and 10 facts, §116; 16 rounds for 12 facts, §138), and after it every question goes to the cortex alone
(`recall` → question code → EC LII → EC LV, no hippocampus). Texts in Russian and English (`tg_bot/texts.py`).

## Limits (from the tests)
- 6, 10 or 12 facts per chat; another night strengthens them (§110, §136). 12 facts at 84% correct (§138), 10 about 90% (§122, 8 rounds).
- The "do not remember" threshold per size (6: 0.0227, 10: 0.044, 12: 0.0385) comes from the §113 rule on one demo memory of that size with
  fact-style cues (§139, `analysis/calib_live.py`); not yet checked on other seeds. Claude writes cues as fact-style sentences (`llm.agent.LIVE_CUES`).
- A night took 7 / 11 / 27 min for 6 / 10 / 12 facts (measured, §139); one night at a time on the box (`~/gpu.lock`), others wait in a queue.
- An answer takes 20–60 s; while a night runs, questions of other chats wait for the GPU.
- Facts and cues are stored in English (`all-MiniLM-L6-v2`); Claude answers in the user's language.

## Files
- `bot.py`: Telegram handlers (python-telegram-bot 21+), progress of the night, footers ("saved 4 of 12", cortex answer with `/debug`).
- `memory.py`: one memory per chat (`out/tg/CHAT_ID/`), the night queue, `BoxBackend` (questions on NEST GPU under the lock).
- `night_box.py`: a night on the box itself (as `llm/gpu_night.py`, without ssh).
- `texts.py`: all messages.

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
