"""All texts of the bot, Russian and English (HTML for Telegram). {…} fields are filled in by bot.py."""

T = {
    "ru": {
        "pick_lang": "Выбери язык / Choose a language",
        "welcome": (
            "👋 <b>Привет! Это память для Claude на спайковой модели гиппокампа.</b>\n\n"
            "Модель — часть мозга крысы в масштабе 12%: около 270 тыс. спайковых нейронов и 85 млн связей "
            "(DG, CA3, CA1, кора EC). Считается на GPU.\n\n"
            "<b>Как это работает:</b>\n"
            "1. Ты говоришь с Claude как с обычным собеседником. Он сам решает, что о тебе запомнить.\n"
            "2. Факт пишется в блокнот, а его код подаётся на вход коры (EC LII).\n"
            "3. По команде /sleep модель «спит»: гиппокамп проигрывает факты, кора учится.\n"
            "4. После сна Claude в новом разговоре не видит старую переписку. На твой вопрос отвечает "
            "<b>только кора</b>, без гиппокампа. Если кора не узнаёт вопрос, память молчит: «не помню».\n\n"
            "<b>Что умеет сейчас (наши тесты):</b>\n"
            "• до 12 фактов за ночь: в тестах кора ставила нужный факт первым в 84% вопросов, при 10 фактах — около 90% (без порога «не помню», вопросы читались вместе);\n"
            "• ответ занимает 20–60 секунд;\n"
            "• сон длится 8–30 минут, в зависимости от числа фактов;\n"
            "• одновременно спит только одна память. Если GPU занят, ты встанешь в очередь."),
        "expect": (
            "📊 <b>Чего ожидать: наши прошлые тесты</b> (12% модели, GPU; номера § — разделы <a href=\"https://github.com/ShakulovElzar/tinyHippo-llm-gpu-fork/blob/llm-work/docs/results/WORKLOG.md\">WORKLOG</a>)\n\n"
            "• <b>6 фактов:</b> 90% верных против 17% без обучения, 4 сида (§104; 8 повторов, малый DG).\n"
            "• <b>10 фактов:</b> 90% против 10% без обучения, 8 сидов из 8, p 0.008 (§115, §127; 8 повторов, полный DG).\n"
            "• <b>12 фактов:</b> 84%, каждый сид не ниже 80%, 4 сида (§138; 16 повторов, полный DG). 14 фактов уже 64%.\n"
            "Эти три строки: нужный факт первый, порога «не помню» нет, все вопросы читались вместе. Выше порога теста оставалось меньше: 52% при 6 фактах, 69% при 10 (§104).\n"
            "• <b>«Не помню»:</b> 18 посторонних вопросов на 4 сидах, ни одного ответа; на 6% своих вопросов молчит (§116; 10 фактов, порог 0.057). "
            "У бота пороги ниже, они подобраны на фактах самих демо: 6 фактов 0.0227, 10 — 0.044, 12 — 0.0385 (§139). С ними при подборе проходило 25%, 15% и 10% посторонних вопросов, такие ответы отсеивает Claude.\n"
            "• <b>Живой разговор с Claude:</b> 4–5 фактов из 5, ни одного выдуманного (§117; 6 фактов, порог 0.057).\n"
            "• <b>Демо этих же настроек (§139):</b> 10 фактов — 8 из 10, 12 фактов — 8 из 12; ни одного выдуманного ответа, "
            "на 3 из 3 вопросов о несказанном молчит. С важностью: факты о здоровье, свадьбе и дне рождения вспомнились все, пропали мелочи.\n"
            "• <b>Как Claude спрашивает память:</b> фразой в стиле факта («The user has a dog that eats a certain food.»). "
            "С такими фразами и новым порогом демо на 10 фактов вспомнило 8 вместо 4 (§139).\n\n"
            "<b>Бот берёт настройки этих тестов:</b> 6 и 10 фактов — 35 групп CA3, 8 повторов сна на факт (§104, §116); "
            "12 фактов — 42 группы, 16 повторов (§138). Порог «не помню» — §139.\n"
            "<b>Порог не ставится руками:</b> его выбирает правило, записанное до тестов (§113): берётся значение, при котором доля верных ответов "
            "минус доля ответов на посторонние вопросы максимальна. В §113 порог подобран на одном сиде и проверен на четырёх других; пороги §139 подобраны на тех же фактах, что и демо, и на других ещё не проверены.\n"
            "Один разговор — это не тест: модель может ошибиться."),
        "btn_setup": "⚙️ Настроить память",
        "pick_size": "<b>Сколько фактов запоминать за ночь?</b>\nЧем больше фактов, тем дольше сон и тем ниже точность.",
        "size_6": "⚡ 6 фактов — 8 повторов, сон около {m} мин, нужный факт первый в 90% (§104)",
        "size_10": "⭐ 10 фактов — 8 повторов, сон около {m} мин, 90% (§115, §127) — лучший",
        "size_12": "🔥 12 фактов — 16 повторов, сон около {m} мин, 84% (§138, край)",
        "pick_mode": (
            "<b>Как распределять сон между фактами?</b>\n\n"
            "В режиме «по важности» важное помнится лучше, но мелочи могут выпасть. "
            "Например, при 10 фактах аллергия получила 22 повтора, а нелюбовь к кинзе 3."),
        "mode_equal": "⚖️ Поровну: все факты одинаково",
        "mode_importance": "❗ По важности: решает Claude (0–1)",
        "mean": " в среднем",
        "mode_name_equal": "поровну", "mode_name_importance": "по важности",
        "ready": (
            "✅ <b>Готово:</b> {n} фактов, режим «{mode}».\n"
            "⚙️ <b>Настройки</b> (как в {src}): 12% модели, полный DG (144 тыс. клеток), {g} групп CA3, повторов сна на факт: {r}, порог «не помню» {thr}.\n\n"
            "<b>Расскажи о себе</b>, по одному факту в сообщении. Например:\n"
            "• «Я недавно переехал в Лиссабон»\n"
            "• «У меня аллергия на пенициллин»\n"
            "• «Моя собака Бруно ест только корм с лососем»\n"
            "• «Уроки виолончели у меня по четвергам»\n\n"
            "Claude сам сохранит факт по-английски: модель кодирует английский текст.\n\n"
            "{help}"),
        "help": (
            "<b>Команды:</b>\n"
            "/sleep — запустить сон\n"
            "/facts — что лежит в блокноте и что уже выучено\n"
            "/new — новый разговор (переписка стирается, память остаётся)\n"
            "/status — состояние сна и очереди\n"
            "/debug — показывать, что ответила кора\n"
            "/reset — стереть всю память и начать заново\n"
            "/lang — сменить язык\n"
            "/help — эта подсказка"),
        "need_setup": "Сначала настрой память: /start",
        "stored": "📝 Записал в блокнот: «{text}»{imp}. <b>{k} из {n}.</b> Вспомнить его можно только после сна.",
        "imp": " (важность {v})",
        "full": "📕 Блокнот заполнен: {n} из {n}. Запусти /sleep. Освободить место: попроси Claude забыть факт.",
        "not_slept": "⏳ Не закреплено: {k} факт(ов). Нужен /sleep.",
        "sleep_again": "🌙 <b>Ночь {n}.</b> Сон снова проиграет все факты из блокнота, новых среди них: {new}. В тесте после второй ночи старые факты вспоминались лучше (§110).",
        "tip_more_sleep": (
            "💡 <b>Память что-то не вспомнила? Дай ей ещё одну ночь:</b> /sleep.\n"
            "• Факты, которые сон повторил вторую ночь подряд, выросли с 76% до 99% (§110, 8 сидов из 8).\n"
            "• Вдвое больше сна дал +16 пунктов: 12 фактов с 69% до 84% (§138).\n"
            "• Две ночи держат 12 фактов на 83% (§136).\n"
            "Можно и <b>дорассказать</b> новые факты до следующей ночи, пока блокнот не заполнен. Так шёл тест двух дней: "
            "5 фактов, ночь, ещё 5, ночь — нужный факт был первым в 111 вопросах из 112 (§116)."),
        "sleep_few": "Для сна нужно хотя бы 2 факта в блокноте. Сейчас: {k}.",
        "sleep_already": "Сон уже идёт или стоит в очереди: /status.",
        "sleep_start": (
            "😴 <b>Принял, засыпаю.</b>\n"
            "Фактов: {k}, повторов на факт в среднем: {r}, всего <b>{e} событий сна</b>. На GPU это около <b>{m} минут</b>.\n\n"
            "<b>Что происходит:</b>\n"
            "1. Гиппокамп (DG → CA3 → CA1) проигрывает каждый факт короткой вспышкой (sharp-wave ripple).\n"
            "2. CA1 будит клетки факта во входе коры (EC LII).\n"
            "3. Связи EC LII → EC LV учатся: кора запоминает, как отвечать на этот код.\n"
            "4. После сна гиппокамп отключается от коры. Вопросы задаются только ей.\n\n"
            "Пока я сплю, на вопросы не отвечаю: GPU занят. Когда закончу, напишу сам."),
        "sleep_queue": "🕐 Сейчас спит другая память. Ты <b>{pos}-й в очереди</b>, начало примерно через {m} мин.",
        "progress_wait": "😴 Сон: жду GPU…",
        "progress": "😴 Сон: {p}% ({d} из {e} событий), осталось около {m} мин.",
        "progress_end": "😴 Сон: события готовы, кора проверяет себя на контрольных вопросах…",
        "busy": "💬 Я ещё отвечаю на прошлое сообщение. Подожди ответа и попробуй снова.",
        "asleep": "😴 Я сплю ({p}%). Отвечу, когда проснусь.",
        "awake": (
            "☀️ <b>Проснулся</b> за {m} мин.\n\n"
            "Начинаю <b>новый разговор</b>: Claude больше не видит, что ты писал. Помнить может только кора.\n\n"
            "<b>Проверь память</b>, спрашивая другими словами:\n"
            "• «В каком городе я живу?»\n"
            "• «Врач выписывает антибиотики. Что ему сказать?»\n"
            "• «Я в зоомагазине, что купить Бруно?»\n\n"
            "Спроси и о том, чего <b>не говорил</b>, например «Как зовут моего брата?». Тогда память должна промолчать.\n\n"
            "Ответ занимает 20–60 секунд. /facts — что лежит в блокноте и что уже выучено, для справки."),
        "sleep_error": "⚠️ Сон не удался: {err}. Попробуй /sleep ещё раз позже.",
        "gpu_busy": "⏳ GPU сейчас занят сном другой памяти. Ответ задержится, примерно до {m} мин.",
        "cortex_hit": "🧠 Кора: «{text}», сходство {s:.2f} (порог {thr:.3f}).",
        "cortex_none": "🧠 Кора: ничего, сходство ниже порога {thr:.3f}. Память молчит.",
        "took": "⏱ {s:.0f} с.",
        "facts_head": "📒 <b>Блокнот:</b> {k} из {n}. ✅ выучено во сне: {s}. ⏳ ждёт сна: {w}.",
        "facts_empty": "📒 Блокнот пуст. Расскажи о себе.",
        "facts_note": "\nБлокнот — это обычная таблица. Отвечает на вопросы кора.",
        "status_sleep": "😴 Сплю: {p}%.",
        "status_queue": "🕐 В очереди: {pos}-й, начало примерно через {m} мин.",
        "status_free": "✅ Не сплю. В блокноте {k} из {n}, выучено во сне: {s}. GPU: {gpu}.",
        "gpu_free": "свободен", "gpu_taken": "занят сном (в очереди {q})",
        "new": "🆕 Новый разговор. Переписка стёрта, память осталась.",
        "debug_on": "🔍 Отладка включена: под ответом видно, что вернула кора.",
        "debug_off": "Отладка выключена.",
        "reset_ask": "Стереть всю память этого чата? Это нельзя отменить.",
        "btn_yes": "Да, стереть", "btn_no": "Отмена",
        "reset_done": "🗑 Память стёрта.", "reset_cancel": "Ок, ничего не стёр.",
        "error": "⚠️ Ошибка: {err}",
        "box_down": "⚠️ GPU-бокс недоступен, попробуй позже.",
    },
    "en": {
        "pick_lang": "Выбери язык / Choose a language",
        "welcome": (
            "👋 <b>Hi! This is a memory for Claude built on a spiking model of the hippocampus.</b>\n\n"
            "The model is part of a rat brain at 12% scale: about 270k spiking neurons and 85M synapses "
            "(DG, CA3, CA1, cortex EC). It runs on a GPU.\n\n"
            "<b>How it works:</b>\n"
            "1. You talk to Claude as usual. Claude decides what to remember about you.\n"
            "2. The fact goes into a notebook, and its code goes into the input of the cortex (EC LII).\n"
            "3. With /sleep the model sleeps: the hippocampus replays the facts and the cortex learns.\n"
            "4. After sleep Claude starts a new conversation and does not see the old one. Your question is answered "
            "<b>by the cortex alone</b>, without the hippocampus. If the cortex does not recognise the question, the memory stays silent: \"I don't remember\".\n\n"
            "<b>What it can do now (our tests):</b>\n"
            "• up to 12 facts per night: in the tests the cortex put the right fact first in 84% of the questions, with 10 facts in about 90% (no \"I don't remember\" threshold, questions read together);\n"
            "• an answer takes 20–60 seconds;\n"
            "• a night takes 8–30 minutes, depending on the number of facts;\n"
            "• only one memory sleeps at a time. If the GPU is busy, you wait in a queue."),
        "expect": (
            "📊 <b>What to expect: our earlier tests</b> (12% model, GPU; § numbers are sections of the <a href=\"https://github.com/ShakulovElzar/tinyHippo-llm-gpu-fork/blob/llm-work/docs/results/WORKLOG.md\">WORKLOG</a>)\n\n"
            "• <b>6 facts:</b> 90% correct vs 17% without learning, 4 seeds (§104; 8 replays, small DG).\n"
            "• <b>10 facts:</b> 90% vs 10% without learning, 8 of 8 seeds, p 0.008 (§115, §127; 8 replays, full DG).\n"
            "• <b>12 facts:</b> 84%, every seed at least 80%, 4 seeds (§138; 16 replays, full DG). 14 facts give 64%.\n"
            "These three lines: the right fact came first, no \"I don't remember\" threshold, all questions read together. Fewer were above the threshold of the test: 52% with 6 facts, 69% with 10 (§104).\n"
            "• <b>\"I don't remember\":</b> 18 off-topic questions on 4 seeds, no answer; silent on 6% of its own questions (§116; 10 facts, threshold 0.057). "
            "The bot's thresholds are lower, fitted on the facts of the demos themselves: 6 facts 0.0227, 10 facts 0.044, 12 facts 0.0385 (§139). While fitting, 25%, 15% and 10% of off-topic questions passed them; Claude filters such answers.\n"
            "• <b>Live talk with Claude:</b> 4–5 of 5 facts, none invented (§117; 6 facts, threshold 0.057).\n"
            "• <b>Demo of these settings (§139):</b> 10 facts — 8 of 10, 12 facts — 8 of 12; no invented answer, "
            "silent on 3 of 3 questions about things never said. With importance: the facts about health, a wedding and a birthday all came back, small details were lost.\n"
            "• <b>How Claude asks the memory:</b> with a sentence in the style of a fact (\"The user has a dog that eats a certain food.\"). "
            "With such sentences and the new threshold the 10-fact demo recalled 8 instead of 4 (§139).\n\n"
            "<b>The bot uses the settings of these tests:</b> 6 and 10 facts — 35 CA3 groups, 8 sleep replays per fact (§104, §116); "
            "12 facts — 42 groups, 16 replays (§138). The \"do not remember\" threshold: §139.\n"
            "<b>The threshold is not set by hand:</b> a rule written before the tests (§113) picks the value with the largest share of right answers "
            "minus the share of answered off-topic questions. In §113 it was set on one seed and checked on four others; the §139 thresholds are fitted on the same facts as the demos and not yet checked on others.\n"
            "One conversation is not a test: the model can be wrong."),
        "btn_setup": "⚙️ Set up the memory",
        "pick_size": "<b>How many facts per night?</b>\nMore facts mean a longer night and lower accuracy.",
        "size_6": "⚡ 6 facts — 8 replays, night about {m} min, right fact first 90% (§104)",
        "size_10": "⭐ 10 facts — 8 replays, night about {m} min, 90% (§115, §127) — best",
        "size_12": "🔥 12 facts — 16 replays, night about {m} min, 84% (§138, edge)",
        "pick_mode": (
            "<b>How should sleep be shared between facts?</b>\n\n"
            "With \"by importance\" important facts are remembered better, but small details may drop out. "
            "For example, with 10 facts an allergy got 22 replays and a dislike of coriander 3."),
        "mode_equal": "⚖️ Equal: every fact the same",
        "mode_importance": "❗ By importance: Claude decides (0–1)",
        "mean": " on average",
        "mode_name_equal": "equal", "mode_name_importance": "by importance",
        "ready": (
            "✅ <b>Done:</b> {n} facts, mode \"{mode}\".\n"
            "⚙️ <b>Settings</b> (as in {src}): 12% model, full DG (144k cells), {g} CA3 groups, sleep replays per fact: {r}, threshold {thr}.\n\n"
            "<b>Tell me about yourself</b>, one fact per message. For example:\n"
            "• \"I just moved to Lisbon\"\n"
            "• \"I am allergic to penicillin\"\n"
            "• \"My dog Bruno only eats salmon food\"\n"
            "• \"My cello lessons are on Thursdays\"\n\n"
            "{help}"),
        "help": (
            "<b>Commands:</b>\n"
            "/sleep — start the night\n"
            "/facts — what is in the notebook and what is learned\n"
            "/new — new conversation (the chat is wiped, the memory stays)\n"
            "/status — sleep and queue status\n"
            "/debug — show what the cortex answered\n"
            "/reset — wipe the whole memory and start again\n"
            "/lang — change the language\n"
            "/help — this help"),
        "need_setup": "Set up the memory first: /start",
        "stored": "📝 Saved to the notebook: \"{text}\"{imp}. <b>{k} of {n}.</b> It can be recalled only after sleep.",
        "imp": " (importance {v})",
        "full": "📕 The notebook is full: {n} of {n}. Run /sleep. To make room, ask Claude to forget a fact.",
        "not_slept": "⏳ Not consolidated: {k} fact(s). Run /sleep.",
        "sleep_again": "🌙 <b>Night {n}.</b> Sleep replays all facts in the notebook again, {new} of them new. In a test the old facts were recalled better after a second night (§110).",
        "tip_more_sleep": (
            "💡 <b>The memory missed something? Give it one more night:</b> /sleep.\n"
            "• Facts replayed on a second night in a row went from 76% to 99% (§110, 8 of 8 seeds).\n"
            "• Twice the sleep gave +16 points: 12 facts from 69% to 84% (§138).\n"
            "• Two nights hold 12 facts at 83% (§136).\n"
            "You can also <b>tell new facts</b> before the next night while the notebook has room. That is how the two-day test ran: "
            "5 facts, a night, 5 more, a night — the right fact came first in 111 of 112 questions (§116)."),
        "sleep_few": "Sleep needs at least 2 facts in the notebook. Now: {k}.",
        "sleep_already": "A night is already running or queued: /status.",
        "sleep_start": (
            "😴 <b>Got it, going to sleep.</b>\n"
            "{k} facts × {r} replays on average = <b>{e} sleep events</b>. On the GPU that takes about <b>{m} minutes</b>.\n\n"
            "<b>What happens:</b>\n"
            "1. The hippocampus (DG → CA3 → CA1) replays each fact in a short burst (sharp-wave ripple).\n"
            "2. CA1 wakes the fact's cells in the cortex input (EC LII).\n"
            "3. The EC LII → EC LV synapses learn: the cortex learns how to answer this code.\n"
            "4. After sleep the hippocampus is cut off from the cortex. Questions go to the cortex alone.\n\n"
            "While I sleep I do not answer questions: the GPU is busy. I will write when I am done."),
        "sleep_queue": "🕐 Another memory is sleeping now. You are <b>number {pos} in the queue</b>, start in about {m} min.",
        "progress_wait": "😴 Sleep: waiting for the GPU…",
        "progress": "😴 Sleep: {p}% ({d} of {e} events), about {m} min left.",
        "progress_end": "😴 Sleep: events done, the cortex checks itself on control questions…",
        "busy": "💬 I am still answering your last message. Wait for the answer and try again.",
        "asleep": "😴 I am asleep ({p}%). I will answer when I wake up.",
        "awake": (
            "☀️ <b>Awake</b> after {m} min.\n\n"
            "Starting a <b>new conversation</b>: Claude no longer sees what you wrote. Only the cortex can remember.\n\n"
            "<b>Test the memory</b> with questions in other words:\n"
            "• \"Which city do I live in?\"\n"
            "• \"The doctor wants to prescribe antibiotics. What should I tell them?\"\n"
            "• \"I am in the pet shop, what should I buy for Bruno?\"\n\n"
            "Also ask about something you <b>never said</b>, e.g. \"What is my brother's name?\". The memory should stay silent.\n\n"
            "An answer takes 20–60 seconds. /facts shows what is in the notebook and what is learned, for reference."),
        "sleep_error": "⚠️ Sleep failed: {err}. Try /sleep again later.",
        "gpu_busy": "⏳ The GPU is busy with another memory's night. The answer may wait up to about {m} min.",
        "cortex_hit": "🧠 Cortex: \"{text}\", similarity {s:.2f} (threshold {thr:.3f}).",
        "cortex_none": "🧠 Cortex: nothing above the threshold {thr:.3f}. The memory stays silent.",
        "took": "⏱ {s:.0f} s.",
        "facts_head": "📒 <b>Notebook:</b> {k} of {n}. ✅ learned in sleep: {s}. ⏳ waiting for sleep: {w}.",
        "facts_empty": "📒 The notebook is empty. Tell me about yourself.",
        "facts_note": "\nThe notebook is a plain table. Questions are answered by the cortex.",
        "status_sleep": "😴 Asleep: {p}%.",
        "status_queue": "🕐 In the queue: number {pos}, start in about {m} min.",
        "status_free": "✅ Awake. Notebook {k} of {n}, learned in sleep: {s}. GPU: {gpu}.",
        "gpu_free": "free", "gpu_taken": "busy with a night (queue {q})",
        "new": "🆕 New conversation. The chat is wiped, the memory stays.",
        "debug_on": "🔍 Debug on: each answer shows what the cortex returned.",
        "debug_off": "Debug off.",
        "reset_ask": "Wipe the whole memory of this chat? This cannot be undone.",
        "btn_yes": "Yes, wipe it", "btn_no": "Cancel",
        "reset_done": "🗑 Memory wiped.", "reset_cancel": "OK, nothing wiped.",
        "error": "⚠️ Error: {err}",
        "box_down": "⚠️ The GPU box is not available, try later.",
    },
}
