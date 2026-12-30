{
const $ = i => document.getElementById(i), D = window.D, T = D.texts;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (k, p = {}) => T[k].replace(/\{(\w+)(?::[^}]*)?\}/g, (m, n) => n in p ? p[n] : m);
const plain = s => s.replace(/<[^>]+>/g, "");
const pct = x => Math.round(x * 100) + "%";
const RU = ["переезд в Лиссабон", "свадьба Клары", "аллергия на пенициллин", "корм для Бруно", "уроки виолончели", "клуб «Бенфика»", "красная «Веспа»", "юбилей бабушки Розы", "полумарафон", "нелюбовь к кинзе"];
const bits = b => { const s = atob(b), o = new Uint8Array(12005); for (let i = 0; i < 12005; i++) o[i] = s.charCodeAt(i >> 3) >> (7 - (i & 7)) & 1; return o; };
const css = (el, v) => { const d = document.createElement("i"); d.style.color = `var(${v})`; el.append(d); const c = getComputedStyle(d).color; d.remove(); return c; };
const tip = $("tip");
const showTip = (e, t) => { tip.textContent = t; tip.style.display = "block"; tip.style.left = Math.min(e.clientX + 12, innerWidth - 270) + "px"; tip.style.top = e.clientY + 14 + "px"; };
document.addEventListener("pointermove", e => { const m = e.target.closest?.("[data-tip]"); if (m) showTip(e, m.dataset.tip); else if (e.target.id !== "heat") tip.style.display = "none"; });
const rows = (id, a, heads) => $(id).innerHTML = a.map(r => "<tr>" + r.map((c, i) => `<td data-l="${heads[i]}">${c}</td>`).join("") + "</tr>").join("");
const pick = (id, opts, cur, cb) => { $(id).innerHTML = opts.map(([v, t]) => `<button data-v="${v}" aria-pressed="${v == cur}">${t}</button>`).join(""); $(id).onclick = e => { const b = e.target.closest("button"); if (!b) return; for (const x of $(id).children) x.setAttribute("aria-pressed", x === b); cb(b.dataset.v); }; };

/* ---------- архитектура ---------- */
const N = {
  tg: [0, 0, "Telegram", "чат человека", "Клиент Telegram и Telegram Bot API. Бот сам забирает новые сообщения через long polling, поэтому у сервера нет открытого порта. Ответы уходят HTML-текстом кусками до 4000 знаков.", "tg_bot/bot.py, main()"],
  claude: [2, 0, "Claude API", "claude-sonnet-5-5", "Ведёт разговор и решает, что запомнить и когда искать в памяти. Получает системную инструкцию, историю текущего разговора и описания трёх инструментов. Уровень усилий medium, предел ответа 16 000 токенов.", "llm/agent.py, MemoryAgent.send()"],
  loop: [0, 1, "Обработчики", "bot.py, asyncio", "Главный поток бота. Девять команд, кнопки и обычный текст. Обновления обрабатываются параллельно, поэтому долгий ответ одному чату не держит остальные.", "tg_bot/bot.py, on_text()"],
  talk: [1, 1, "talk()", "рабочий поток", "Один ход разговора. Берёт замок чата, вызывает Claude и собирает строки под ответом: что записано, сколько мест занято, что ответила кора.", "tg_bot/bot.py, talk()"],
  agent: [2, 1, "MemoryAgent", "история разговора", "Хранит сообщения текущего разговора в памяти процесса и крутит цикл инструментов, пока Claude их вызывает. /new, начало и конец сна стирают эту историю.", "llm/agent.py, MemoryAgent"],
  tools: [3, 1, "Инструменты", "remember, recall, forget", "Три функции, которые может вызвать Claude. Инструмента sleep в боте нет: сон запускает только человек. remember отказывает, если мест больше нет.", "tg_bot/memory.py, bot_tools()"],
  nights: [4, 1, "Nights", "очередь, свой поток", "Очередь ночей в порядке прихода. Отдельный поток берёт по одной ночи, поэтому одновременно спит только одна память.", "tg_bot/memory.py, Nights"],
  prog: [0, 2, "show_progress", "раз в 60 секунд", "Читает из лога строки «Epoch 14/24 done» и правит одно и то же сообщение в чате: процент, номер события, сколько минут осталось.", "tg_bot/bot.py, show_progress()"],
  chat: [1, 2, "Chat", "настройки и замок", "Один объект на чат. Держит настройки, замок «одно сообщение за раз», память и агента. Создаётся при первом сообщении и поднимается с диска после перезапуска.", "tg_bot/memory.py, Chat"],
  back: [2, 2, "BoxBackend", "места, ночи, оценки", "Сама память. Держит 6, 10 или 12 мест и помнит, какой факт учила последняя ночь на каждом месте. Запускает все отдельные процессы и считает оценки фактов.", "tg_bot/memory.py, BoxBackend, llm/backends/tinyhippo.py, TinyHippoLiveBackend"],
  serv: [3, 2, "MemoryService", "порог и тексты", "Прослойка между инструментами и моделью. Хранит тексты в SQLite, отбрасывает ответы ниже порога и записывает время каждого вызова.", "llm/memory_service.py, MemoryService"],
  codes: [0, 3, "make_ec_codes.py", "текст в 3601 клетку", "Кодировщик all-MiniLM-L6-v2 на CPU в своём окружении: ему нужен numpy 2, а NEST GPU работает с numpy 1.21. Факт и вопрос проходят один и тот же путь.", "analysis/make_ec_codes.py"],
  probe: [1, 3, "cortex_probe.py", "вопрос к коре", "Строит только EC LII и EC LV, 19 тысяч клеток, и ставит выученные веса. Гиппокампа здесь нет совсем. Каждый вопрос показывает 8 раз с новым шумом.", "cortex_probe.py"],
  join: [2, 3, "join_nights.py", "спайки в веса", "Складывает спайки всех ночей чата и заново считает веса EC LII → EC LV от начала. Проверяет, что у всех ночей одна и та же кора.", "analysis/join_nights.py"],
  night: [3, 3, "night_box.py", "симуляция ночи", "Берёт замок GPU и запускает replay_scaled.py на NEST GPU со всей сетью, не дольше часа. Потом оставляет из полного файла только нужное для обучения и удаляет полный файл.", "tg_bot/night_box.py"],
  lock: [4, 3, "gpu.lock", "одна задача на GPU", "Файл-замок. Ночь держит его всю симуляцию, вопрос держит его несколько секунд. Кто пришёл вторым, ждёт, но не дольше часа: потом будет ошибка, а не вечное ожидание.", "flock ~/gpu.lock"],
  set: [0, 4, "settings.json", "язык, размер, режим", "Четыре поля: lang, size, mode, debug. Размер и режим меняются только через /reset.", "tg_bot/memory.py, Chat.save()"],
  learned: [1, 4, "learned{k}.h5", "веса после ночи k", "1 440 600 выученных весов и спайки всех ночей. Это и есть долговременная память. Команда «забудь» её не меняет. На диске остаются файлы последних четырёх ночей.", "около 33 МБ"],
  state: [2, 4, "state.json", "места и ночи", "places: что лежит на каждом месте сейчас, вместе с текстом факта. brain.slept: что на этом месте учила последняя ночь. Сравнение этих двух списков решает, может ли место отвечать.", "llm/backends/tinyhippo.py, _save()"],
  nfile: [3, 4, "Файлы ночи k", "спайки, тексты, лог", "night{k}.h5 со спайками, night{k}_facts.json и night{k}_texts.json с текстами фактов, коды и лог. Остаются на диске до /reset.", "около 10 МБ на ночь"],
  db: [4, 4, "memory.db", "SQLite, тексты фактов", "Таблица memories с текстами, номерами и важностью, таблица calls со временем каждого вызова. По номеру из модели сервис находит здесь текст факта.", "llm/memory_service.py"],
  ecii: [0, 5, "EC LII", "12 005 клеток", "Вход коры. Код факта и код вопроса включают здесь 30% клеток.", "энторинальная кора, слои II/III"],
  dg: [1, 5, "DG", "143 990 клеток", "Зубчатая извилина. В ночи участвует как часть сети. Разделять похожие факты не помогает: в пробе на модели 1% она не разделила их и с усиленным входом (§130). С дополнительным торможением разделяла лучше, чем вход, но весь тест не прошла (§135, тоже 1%). В настройках бота это не проверяли.", "зернистые клетки"],
  ca3: [2, 5, "CA3", "39 585 клеток", "Здесь начинается вспышка сна. У каждого места памяти свои группы клеток. При 10 местах и 35 группах место p занимает группы p, p+10, p+20 и иногда p+30.", "31 675 поверхностных и 7 910 глубоких"],
  ca1: [3, 5, "CA1", "55 195 клеток", "Передаёт вспышку из CA3 в кору. Во сне связь CA1 → EC LII усилена в 1.3 раза, иначе просыпается слишком мало клеток факта (§120).", "пирамидные клетки"],
  eclv: [4, 5, "EC LV", "7 203 клетки", "Выход коры. По его активности на вопрос бот считает оценку каждого факта.", "энторинальная кора, слой V"]
};
const X0 = 34, CW = 160, GAP = 26, BH = 50, RY = [32, 146, 252, 372, 492, 612];
const box = k => { const [c, r] = N[k]; return { c, r, x: X0 + c * (CW + GAP), y: RY[r], cx: X0 + c * (CW + GAP) + CW / 2, cy: RY[r] + BH / 2 }; };
const ZONES = [["Интернет", 0, 0], ["Процесс бота", 1, 2], ["Процессы", 3, 3], ["Файлы чата", 4, 4], ["Модель", 5, 5]];

function pts(a, b, k) {
  const A = box(a), B = box(b), d = k * 13;
  if (A.r === B.r) {
    const s = Math.sign(B.c - A.c);
    if (Math.abs(B.c - A.c) === 1) return [[s > 0 ? A.x + CW : A.x, A.cy + d], [s > 0 ? B.x : B.x + CW, A.cy + d]];
    const y = A.y - 14 - Math.abs(d); return [[A.cx + d, A.y], [A.cx + d, y], [B.cx + d, y], [B.cx + d, B.y]];
  }
  const dn = B.r > A.r, y1 = dn ? A.y + BH : A.y, y2 = dn ? B.y : B.y + BH;
  if (Math.abs(A.r - B.r) === 1) { if (A.c === B.c) return [[A.cx + d, y1], [A.cx + d, y2]]; const m = (y1 + y2) / 2 + d * .7; return [[A.cx + d, y1], [A.cx + d, m], [B.cx + d, m], [B.cx + d, y2]]; }
  const right = B.c > A.c || (B.c === A.c && A.c < 4), g = right ? A.x + CW + GAP / 2 : A.x - GAP / 2, m = y2 + (dn ? -20 : 20) + d * .5;
  return [[right ? A.x + CW : A.x, A.cy + d], [g + d * .4, A.cy + d], [g + d * .4, m], [B.cx + d, m], [B.cx + d, y2]];
}
const mid = p => { let b = 0, r; for (let i = 1; i < p.length; i++) { const l = Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); if (l > b) { b = l; r = [(p[i][0] + p[i - 1][0]) / 2, (p[i][1] + p[i - 1][1]) / 2]; } } return r; };

/* шаг: [откуда, куда, сдвиг, заголовок, объяснение, место в коде, пример, сообщения чата] */
const B = (k, p, kb) => ({ html: fmt(k, p), kb }), ME = t => ({ me: t }), C = t => ({ html: esc(t) });
const L = ["The user recently moved to Lisbon.", "The user is allergic to penicillin.", "The user's dog Bruno only eats salmon-flavored food."];
const R = {
  setup: ["Настройка", "Тексты текущей версии бота", [
    ["tg", "loop", -1, "Человек отправляет /start", "Бот забирает обновление через long polling. Объект чата создаётся при первом сообщении, папка на диске тоже. Язык по умолчанию берётся из настроек Telegram.", "tg_bot/bot.py, cmd_start()", "language_code начинается с ru → русский, иначе английский", [ME("/start"), B("pick_lang", {}, ["*Русский", "English"])]],
    ["loop", "tg", 1, "Приветствие, ожидания и выбор размера", "После выбора языка бот отправляет три сообщения: как работает память, чего ждать по тестам и кнопки с размером. Минуты в кнопках считаются по длине ночи с полным блокнотом.", "tg_bot/bot.py, welcome()", "минуты = (факты · повторы · 8 с + 120 с) / 60\n6 → 8 мин,  10 → 13 мин,  12 → 28 мин", [B("welcome"), B("expect"), B("pick_size", {}, ["*" + fmt("size_6", { m: 8 }), fmt("size_10", { m: 13 }), fmt("size_12", { m: 28 })])]],
    ["loop", "chat", 0, "Размер и режим сохраняются в чате", "Режим решает, как делить сон. «Поровну» даёт всем фактам одинаково. «По важности» даёт больше повторов тому, что Claude счёл важным.", "tg_bot/bot.py, on_button()", "callback_data: size:6 → mode:equal", [B("pick_mode", {}, ["*" + T.mode_equal, T.mode_importance])]],
    ["chat", "set", 0, "Настройки пишутся на диск", "Файл переживает перезапуск бота. Поменять размер или режим потом нельзя: только /reset.", "tg_bot/memory.py, Chat.save()", '{"lang": "ru", "size": 6, "mode": "equal", "debug": false}', []],
    ["chat", "back", 0, "Создаётся память", "Chat.open() собирает модель памяти, сервис и агента. Сид у всех чатов один, 202, поэтому обучаемые связи коры вначале у всех одинаковы. Связи гиппокампа с клетками факта программа каждую ночь строит заново по кодам фактов. Они не выучены.", "tg_bot/memory.py, Chat.open()", "BoxBackend(n_slots=6, seed=202, scale=12)\n--n-groups 35 --schaffer-k 500\nпорог 0.0227", []],
    ["back", "state", 0, "Пустые места пишутся на диск", "Шесть пустых мест, ни одной ночи. С этого момента чат готов принимать факты.", "llm/backends/tinyhippo.py, forget_all()", '{"places": [null, null, null, null, null, null],\n "brain": {"slept": [null, …], "nights": [], "flags": []}}', []],
    ["loop", "tg", -1, "Бот готов", "Бот показывает настройки, примеры фактов и список команд.", "tg_bot/bot.py, on_button()", null, [B("ready", { n: 6, mode: T.mode_name_equal, src: "§104, §116, §139", g: 35, r: 8, thr: "0.023", help: T.help })]]]],
  remember: ["Запомнить", "Реплики из самотеста 16 декабря", [
    ["tg", "loop", -1, "Человек рассказывает о себе", "Обработчик проверяет: память настроена, чат не спит и не стоит в очереди. Во время сна сообщение не попадает к Claude.", "tg_bot/bot.py, on_text()", null, [ME("У меня аллергия на пенициллин, имей в виду.")]],
    ["loop", "talk", 0, "Ход уходит в рабочий поток", "Главный поток свободен и каждые 4,5 секунды показывает «печатает». Замок чата не даёт двум сообщениям одного чата идти одновременно.", "tg_bot/bot.py, talk()", "with c.lock:\n    answer = c.agent.send(text)", []],
    ["talk", "agent", 0, "Агент добавляет реплику в историю", "В истории лежит только текущий разговор. Прошлых разговоров Claude не видит.", "llm/agent.py, MemoryAgent.send()", null, []],
    ["agent", "claude", -1, "Запрос к Claude", "Вместе с историей уходит инструкция: хранить один факт за вызов, писать факты по-английски, пропускать пустую болтовню.", "tg_bot/memory.py, BOT_SYSTEM", 'model: "claude-sonnet-5-5"\neffort: "medium"\ntools: remember, recall, forget', []],
    ["claude", "agent", 1, "Claude решает записать факт", "Claude переводит факт на английский и ставит важность от 0 до 1. Кодировщик работает с английским текстом, поэтому язык важен.", "llm/agent.py, remember()", 'remember(\n  fact = "The user is allergic to penicillin.",\n  importance = 0.9        # пример, в логе число не записано\n)', []],
    ["agent", "tools", 0, "Вызов инструмента", "Если все места заняты, инструмент вернёт отказ. Сон мест не освобождает, поэтому Claude предложит забыть один из фактов.", "tg_bot/memory.py, remember()", 'if None not in b.places:\n    return "not stored: the memory is full (6 facts); …"', []],
    ["tools", "serv", 0, "Сервис даёт факту номер", "Номер случайный, 12 знаков. По нему модель и таблица текстов находят друг друга.", "llm/memory_service.py, remember()", "mid = uuid4().hex[:12]", []],
    ["serv", "db", 0, "Текст ложится в SQLite", "Это и есть «блокнот». Сначала пишется текст, потом место: если программа упадёт между ними, при запуске факт снова получит место. Кора считает по клеткам, не по словам, но текст факта лежит и в файлах модели.", "llm/memory_service.py, remember()", "INSERT INTO memories\n  (id, text, session, created_at, sleeps_at_creation, importance)", []],
    ["serv", "back", 0, "Факт занимает первое свободное место", "Место важно: за ним закреплены свои группы клеток CA3. В режиме «поровну» важность не передаётся и остаётся 0.5.", "llm/backends/tinyhippo.py, remember()", "places[places.index(None)] = [memory_id, text, importance]", []],
    ["back", "state", 0, "Место сохраняется на диск", "Факт записан, но кора его ещё не знает: номер на месте не совпадает с тем, что учила последняя ночь.", "llm/backends/tinyhippo.py, _save()", 'places[1] = ["…", "The user is allergic to penicillin.", 0.5]\nbrain.slept[1] = null', []],
    ["agent", "claude", -1, "Результат возвращается к Claude", "Claude получает ответ инструмента и пишет реплику человеку. От первого ответа Claude до второго прошло 1,4 секунды.", "llm/agent.py, MemoryAgent.send()", "stored as …", []],
    ["loop", "tg", 1, "Ответ и подпись в чате", "Подпись добавляет бот, а не Claude. Он сравнивает занятые места до и после хода.", "tg_bot/bot.py, talk()", null, [C("Записал: у вас аллергия на пенициллин. Буду учитывать это в разговорах. Если понадобится, в Португалии стоит сообщать об аллергии врачам и фармацевтам."), B("stored", { text: L[1], imp: "", k: 2, n: 6 })]]]],
  sleep: ["Сон", "Самотест 16 декабря, 3 факта, тексты текущей версии", [
    ["tg", "loop", -1, "Человек отправляет /sleep", "Нужны хотя бы два факта: образы фактов сравниваются со средним, а у одного факта среднего нет. История разговора стирается сразу.", "tg_bot/bot.py, cmd_sleep()", "3 факта · 8 повторов = 24 события\n(24 · 8 с + 120 с) / 60 ≈ 5 мин", [ME("/sleep"), B("sleep_start", { k: 3, r: 8, e: 24, m: 5 })]],
    ["loop", "nights", 0, "Ночь встаёт в очередь", "Если спит другая память, бот назовёт номер в очереди и примерное ожидание. Очередь живёт только в памяти процесса.", "tg_bot/memory.py, Nights.add()", null, []],
    ["loop", "prog", 0, "Запускается показ прогресса", "Раз в минуту бот читает лог ночи и правит одно сообщение.", "tg_bot/bot.py, show_progress()", "Epoch 14/24 done (…s elapsed)", [B("progress", { p: 58, d: 14, e: 24, m: 2 })]],
    ["nights", "serv", 0, "Поток очереди начинает ночь", "Сервис передаёт число повторов модели. Все факты блокнота берутся на момент старта.", "tg_bot/memory.py, Nights._work()", "chat.service.sleep(8)", []],
    ["back", "codes", 0, "Факты превращаются в коды", "Каждый текст даёт список из 3601 клетки EC LII. Пустые места получают пустой код.", "llm/backends/tinyhippo.py, _codes()", "night1_texts.json → night1_codes.json", []],
    ["back", "night", 0, "Запуск полной модели", "Бот составляет расписание: какой факт проигрывать в каком событии. Связи CA1 → EC LII при этом строятся по кодам фактов. Со второй ночи шум новый, а начальные связи EC LII → EC LV те же: это проверяет join_nights.py.", "llm/backends/tinyhippo.py, _sleep()", "--sleep-schedule 0,1,2,0,1,2,…\n--sleep-ca1-ec-gain 1.3\n--noise-seed 100202    # только со второй ночи", []],
    ["night", "lock", 0, "Замок GPU", "Пока идёт эта симуляция, вопросы других чатов ждут.", "tg_bot/night_box.py", "flock -w 3600 ~/gpu.lock timeout -k 30 3600 \\\n  python -u replay_scaled.py --backend nestgpu …", []],
    ["night", "ca3", 0, "Гиппокамп проигрывает факт", "Вспышка идёт по группам CA3 этого места: при 6 местах шаг около 20 мс, при 10 местах 34 мс. В полной сети 272 966 клеток.", "replay_scaled.py", "6 мест, 35 групп:\nместо 2 → группы CA3 2, 8, 14, 20, 26, 32", []],
    ["ca3", "ca1", 0, "Вспышка переходит в CA1", "Из CA1 она идёт в оба слоя коры.", "replay_scaled.py", null, []],
    ["ca1", "ecii", 0, "Просыпаются клетки факта", "В EC LII за событие включается в среднем " + pct(D.ownActive.reduce((s, x) => s + x[0], 0) / 10) + " клеток кода факта и только " + pct(D.ownActive.reduce((s, x) => s + x[1], 0) / 10) + " остальных.", "ночь демо, 80 событий", null, []],
    ["ca1", "eclv", 0, "Кора отвечает своим образом", "В EC LV загорается одна из групп этого места. Образ за 30–50 мс становится подписью факта.", "ночь демо, 80 событий", null, []],
    ["night", "nfile", 0, "Остаются только спайки коры", "Полный файл удаляется. В маленьком лежат спайки EC LII и EC LV и список связей.", "tg_bot/night_box.py", "night1_full.h5 → night1.h5 (около 10 МБ)", [B("progress_end")]],
    ["nfile", "join", -1, "Спайки всех ночей складываются", "Каждая новая ночь добавляется к прошлым, и веса считаются от начала.", "analysis/join_nights.py", "join_nights.py --final learned2.h5 night1.h5 night2.h5", []],
    ["join", "learned", 1, "Готовы выученные веса", "Здесь и появляется долговременная память.", "analysis/relearn.py", "w = clip(w + 0.1 · Δx · Δy, 0.1, 1.9)", []],
    ["learned", "probe", 0, "Двенадцать посторонних вопросов", "Кору спрашивают о магнитах, сыре и кактусах. Средний ответ становится нулевой линией для будущих вопросов.", "llm/backends/tinyhippo.py, load()", '"How do magnets work?", "How is cheese made?", …', []],
    ["back", "state", 0, "Ночь засчитана", "Только теперь факты этой ночи можно вспомнить. Если любой шаг до этого упал, старая память остаётся рабочей.", "llm/backends/tinyhippo.py, load()", 'brain.slept = [id0, id1, id2, null, null, null]\nbrain.nights = ["night1.h5"]', []],
    ["loop", "tg", 1, "Бот просыпается", "Начинается новый разговор. Claude не видит старой переписки, помнить может только кора.", "tg_bot/bot.py, after_night()", null, [B("awake", { m: 5 }), B("tip_more_sleep")]]]],
  ask: ["Вопрос", "Реплики из самотеста 16 декабря", [
    ["tg", "loop", -1, "Человек спрашивает другими словами", "В вопросе нет слов «аллергия» и «пенициллин».", "tg_bot/bot.py, on_text()", null, [ME("Врач хочет выписать мне антибиотики. Что ему сказать?")]],
    ["loop", "talk", 0, "Ход уходит в рабочий поток", "Если GPU занят чужой ночью, бот сразу предупредит о задержке.", "tg_bot/bot.py, on_text()", null, []],
    ["talk", "agent", 0, "Новая история разговора", "После сна в истории только этот вопрос.", "llm/agent.py, MemoryAgent.send()", null, []],
    ["agent", "claude", -1, "Claude видит вопрос без памяти", "Инструкция требует вызвать recall, если ответ может зависеть от прошлого.", "llm/agent.py, SYSTEM", null, []],
    ["claude", "agent", 1, "Claude пишет подсказку для коры", "Подсказка похожа на записанный факт, но без ответа. Такие фразы дают более высокие оценки, чем ключевые слова (§139).", "llm/agent.py, LIVE_CUES", 'recall(cue = "The user has an allergy or drug reaction\n              to a medication.")   # фраза из демо на 10 фактов', []],
    ["agent", "tools", 0, "Вызов recall", "Claude может попросить до 10 лучших фактов, обычно берёт 3.", "llm/agent.py, recall()", null, []],
    ["tools", "serv", 0, "Сервис засекает время", "Каждый вызов пишется в таблицу calls.", "llm/memory_service.py, recall()", null, []],
    ["serv", "back", 0, "Модель получает подсказку", "Если ночей ещё не было, ответ пустой сразу, без GPU.", "llm/backends/tinyhippo.py, recall()", "if not k_nights: return []", []],
    ["back", "codes", 0, "Подсказка становится кодом", "Те же 3601 клетки, та же матрица, что и для фактов.", "llm/backends/tinyhippo.py, _codes()", null, []],
    ["back", "probe", 0, "Кору спрашивают отдельно", "Процесс берёт замок GPU и строит только два слоя коры с весами последней ночи.", "llm/backends/tinyhippo.py, _ask()", "cortex_probe.py learned1.h5 question_answer.h5 --repeats 8", []],
    ["probe", "ecii", 0, "Код включает клетки EC LII", "Восемь показов с новым шумом сглаживают случайность.", "cortex_probe.py", null, []],
    ["ecii", "eclv", 0, "EC LV отвечает по выученным связям", "Гиппокампа в этой сети нет. Ответ зависит только от весов коры.", "cortex_probe.py", null, []],
    ["back", "serv", 1, "Оценки фактов", "Место отвечает, только если его факт учила последняя ночь. Модель отдаёт столько лучших фактов, сколько попросил Claude, а сервис отбрасывает всё ниже порога.", "llm/backends/tinyhippo.py, place_scores(), memory_service.py, recall()", "демо на 10 фактов:\nаллергия 0.096  ≥ 0.044  → вернуть\nкинза    0.015  < 0.044  → отбросить", []],
    ["db", "serv", 0, "Номер превращается в текст", "Из таблицы берётся сам факт.", "llm/memory_service.py, recall()", "SELECT text FROM memories WHERE id = ?", []],
    ["agent", "claude", -1, "Claude получает факт", "Если фактов не нашлось, Claude получает «no matching memories» и обязан сказать, что не помнит.", "llm/agent.py, recall()", "[0f7ed07c772f] (score 0.10) The user is allergic to penicillin …", []],
    ["loop", "tg", 1, "Ответ", "Claude проверяет, подходит ли факт к вопросу. С /debug под ответом видно, что вернула кора.", "tg_bot/bot.py, talk()", null, [C("Первым делом скажите врачу, что у вас аллергия на пенициллин. Это главное, потому что от неё зависит, какой антибиотик вам подойдёт."), ME("Как зовут моего брата?"), C("Я не помню, как зовут вашего брата. Вы мне об этом не говорили, по крайней мере в сохранённых воспоминаниях этого нет.")]]]],
  forget: ["Забыть", "Пример: этих реплик нет в логах, путь взят из кода", [
    ["tg", "loop", -1, "Человек просит забыть", "Команды /forget нет. Подойдёт любая просьба словами.", "tg_bot/bot.py, on_text()", null, [ME("/facts"), { html: fmt("facts_head", { k: 10, n: 10, s: 10, w: 0 }) + "\n" + D.facts.map((f, i) => `${i + 1}. ✅ ${esc(f)}`).join("\n") + T.facts_note }, ME("Забудь, пожалуйста, что у меня аллергия на пенициллин.")]],
    ["loop", "talk", 0, "Обычный ход разговора", "Для бота это такое же сообщение, как любое другое.", "tg_bot/bot.py, talk()", null, []],
    ["agent", "claude", -1, "Claude читает инструкцию", "«When the user asks you to forget something, recall it first, then call forget with the id of the matching memory».", "llm/agent.py, SYSTEM", null, []],
    ["claude", "agent", 1, "Сначала recall", "Claude нужен номер факта. Если факт записан в этом же разговоре, номер уже есть в истории: remember вернул «stored as …».", "llm/agent.py, recall()", 'recall(cue = "The user has an allergy to a medication.")\n→ [0f7ed07c772f] (score 0.10) The user is allergic to penicillin …', []],
    ["back", "probe", 0, "Поиск идёт через кору", "Поэтому забывание после сна ждёт GPU, как и вопрос. Если кора не узнала подсказку, номера нет и удалить нечего.", "llm/backends/tinyhippo.py, recall()", null, []],
    ["agent", "tools", 0, "Потом forget", "Удаляется один факт за вызов. Подтверждения бот не просит.", "llm/agent.py, forget()", 'forget(memory_id = "0f7ed07c772f")', []],
    ["tools", "serv", 0, "Сервис проверяет номер", "Если такого номера нет, инструмент ответит «no memory with id …» и ничего не изменит. Повторный вызов безопасен.", "llm/memory_service.py, forget()", "SELECT 1 FROM memories WHERE id = ?", []],
    ["serv", "db", 0, "Строка удаляется из таблицы", "Сначала текст, потом место: если программа упадёт между ними, при запуске место тоже освободится. По номеру факт больше не найти. Байты в файле SQLite остаются, пока их не займёт новая запись.", "llm/memory_service.py, forget()", "DELETE FROM memories WHERE id = ?", []],
    ["serv", "back", 0, "Место освобождается", "Место сразу доступно для нового факта. Если модель не смогла сохранить это на диск, строка возвращается в таблицу.", "llm/backends/tinyhippo.py, forget()", "places = [None if m and m[0] == memory_id else m\n          for m in places]", []],
    ["back", "state", 0, "Новый список мест на диске", "brain.slept не меняется: ночь по-прежнему помнит, что учила на этом месте. Номера больше не совпадают, поэтому место молчит.", "llm/backends/tinyhippo.py, _save()", 'places[2]      = null\nbrain.slept[2] = "0f7ed07c772f"', []],
    ["agent", "claude", -1, "Подтверждение", "Но в текущем разговоре факт ещё виден Claude: он в истории сообщений. Полностью он уйдёт после /new или сна.", "llm/agent.py, forget()", "forgot 0f7ed07c772f", []],
    ["loop", "tg", 1, "Бот отвечает", "Отдельной подписи о забывании бот не добавляет. Проверить можно через /facts.", "tg_bot/bot.py, talk()", null, [C("Готово, я удалил запись об аллергии на пенициллин.")]],
    ["back", "learned", 0, "Веса не изменились", "Команда «забудь» не меняет в коре ни одного веса. Следующие ночи не повторяют этот факт. В тесте его связи в среднем не изменились, но другие факты стали чаще побеждать (§149).", "llm/backends/tinyhippo.py, forget()", "оценка места 2 до и после forget: 0.096 и 0.096", []]]],
  reset: ["Сброс", "Тексты текущей версии бота", [
    ["tg", "loop", -1, "Человек отправляет /reset", "Это единственная команда с подтверждением.", "tg_bot/bot.py, cmd_reset()", null, [ME("/reset"), B("reset_ask", {}, ["*" + T.btn_yes, T.btn_no])]],
    ["loop", "nights", 0, "Проверка: чат не спит", "Если ночь идёт или ждёт в очереди, сброс откажет. Удалять папку во время симуляции нельзя.", "tg_bot/bot.py, on_button()", "if NIGHTS.position(c) is not None: …", []],
    ["loop", "chat", 0, "Замок чата", "Если Claude ещё отвечает, бот просит подождать и ничего не стирает.", "tg_bot/bot.py, on_button()", "if not c.lock.acquire(blocking=False): …   # «я ещё отвечаю»\nc.reset()", []],
    ["chat", "set", 0, "Папка чата удаляется целиком", "Уходят тексты, места, все ночи, веса, логи и коды. Потом создаётся пустая папка. Остаются только язык и режим отладки.", "tg_bot/memory.py, Chat.reset()", "shutil.rmtree(self.dir)\ncfg = {lang: …, size: null, mode: null, debug: …}", []],
    ["loop", "tg", 1, "Снова выбор размера", "Память начинается с нуля. Общий лог бота в out/tg_bot.log этой командой не стирается.", "tg_bot/bot.py, on_button()", null, [B("reset_done"), B("pick_size", {}, [fmt("size_6", { m: 8 }), fmt("size_10", { m: 13 }), fmt("size_12", { m: 28 })])]]]]
};

let route = "forget", step = 0, node = null, timer = null;
const S = () => R[route][2];
function drawMap() {
  const st = S(), used = new Set(st.flatMap(s => [s[0], s[1]])), cur = st[step];
  let h = `<defs>${[["a", "var(--v)"], ["b", "var(--o)"], ["c", "var(--line)"]].map(([i, c]) => `<marker id="m${i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" fill="${c}"/></marker>`).join("")}</defs>`;
  for (const [t, a, b] of ZONES) {
    const y = RY[a] - 22, hh = RY[b] + BH + 16 - y;
    h += `<rect x="4" y="${y}" width="950" height="${hh}" rx="12" fill="var(--pan)"/><text transform="translate(21 ${y + hh / 2}) rotate(-90)" text-anchor="middle" font-size="12" font-weight="600" fill="var(--mute)">${t}</text>`;
  }
  const seen = {}, E = st.map((s, i) => ({ s, i })).filter(({ s, i }) => { const k = s.slice(0, 3).join(); if (k in seen) { if (i <= step) seen[k] = i; return false; } seen[k] = i; return true; });
  const line = (s, c, w, m, cl = "") => `<path class="${cl}" d="M${pts(s[0], s[1], s[2]).map(p => p.map(v => v.toFixed(1)).join(" ")).join("L")}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linejoin="round" marker-end="url(#m${m})"/>`;
  for (const { s, i } of E) h += line(s, i < step ? "var(--v)" : "var(--line)", 2, i < step ? "a" : "c");
  h += line(cur, "var(--o)", 3.5, "b", "flow");
  for (const k in N) {
    const b = box(k), [, , t, u] = N[k], on = cur[0] === k || cur[1] === k, us = used.has(k);
    h += `<g class="nd" data-k="${k}" tabindex="0" role="button" aria-label="${esc(t)}: ${esc(u)}" opacity="${us ? 1 : .5}"><rect x="${b.x}" y="${b.y}" width="${CW}" height="${BH}" rx="8" fill="${node === k ? "var(--soft)" : "var(--bg)"}" stroke="${on ? "var(--o)" : us ? "var(--v)" : "var(--line)"}" stroke-width="${on ? 3 : 1.5}"/><text x="${b.cx}" y="${b.y + 21}" text-anchor="middle" font-size="14" font-weight="600" fill="var(--ink)">${esc(t)}</text><text x="${b.cx}" y="${b.y + 38}" text-anchor="middle" font-size="12" fill="var(--mute)">${esc(u)}</text></g>`;
  }
  const [mx, my] = mid(pts(cur[0], cur[1], cur[2]));
  h += `<circle cx="${mx}" cy="${my}" r="12" fill="var(--o)" stroke="var(--bg)" stroke-width="2"/><text x="${mx}" y="${my + 4.5}" text-anchor="middle" font-size="13" font-weight="700" fill="var(--bg)">${step + 1}</text>`;
  const m = $("map"); m.setAttribute("viewBox", "0 0 958 688"); m.innerHTML = h;
  const mb = $("mapbox"); mb.scrollLeft = mx / 958 * m.clientWidth - mb.clientWidth / 2;   // на узком экране активная стрелка в середине
}
function drawChat() {
  const st = S(), c = $("chat"); let h = "";
  st.slice(0, step + 1).forEach((s, i) => s[7].forEach(m => {
    const txt = m.me ? esc(m.me) : m.html, long = plain(txt).length > 420, nw = i === step ? " new" : "";
    h += `<div class="bub${m.me ? " me" : ""}${nw}${long ? " cut" : ""}"><div>${txt}</div>${long ? "<button>Показать целиком</button>" : ""}${m.kb ? `<div class="kb">${m.kb.map(k => k[0] === "*" ? `<span class="hit">${esc(k.slice(1))}</span>` : `<span>${esc(k)}</span>`).join("")}</div>` : ""}</div>`;
  }));
  c.innerHTML = h; const nw = c.querySelector(".new"); c.scrollTop = nw ? nw.offsetTop - c.offsetTop - 12 : c.scrollHeight;
}
function drawDet() {
  if (node) { const n = N[node]; $("det").innerHTML = `<h3>${esc(n[2])}</h3><p class="s">${esc(n[3])}</p><p>${esc(n[4])}</p><p><code>${esc(n[5])}</code></p><p style="margin-top:14px"><b>Где участвует:</b> ${Object.values(R).filter(r => r[2].some(s => s[0] === node || s[1] === node)).map(r => r[0].toLowerCase()).join(", ") || "работает внутри модели, отдельного шага нет"}.</p><button id="bk">Вернуться к шагу ${step + 1}</button>`; $("bk").onclick = () => { node = null; draw(); }; return; }
  const s = S()[step]; $("det").innerHTML = `<h3>${step + 1}. ${esc(s[3])}</h3><p class="s">${esc(N[s[0]][2])} → ${esc(N[s[1]][2])}</p><p>${esc(s[4])}</p><p><code>${esc(s[5])}</code></p>${s[6] ? `<pre tabindex="0"><code>${esc(s[6])}</code></pre>` : ""}`;
}
function draw() {
  const st = S(); drawMap(); drawChat(); drawDet(); $("src").textContent = R[route][1];
  $("steps").innerHTML = st.map((s, i) => `<li><button data-i="${i}"${i === step ? ' aria-current="step"' : ""}><span>${i + 1}</span><span>${esc(s[3])}</span></button></li>`).join("");
  const c = $("steps").querySelector("[aria-current]"), o = $("steps"); if (c) { const y = c.offsetTop - o.offsetTop; if (y < o.scrollTop || y > o.scrollTop + o.clientHeight - 44) o.scrollTop = y - 80; }
  $("pos").max = st.length - 1; $("pos").value = step; $("cnt").textContent = `Шаг ${step + 1} из ${st.length}`; $("prev").disabled = !step; $("next").disabled = step === st.length - 1;
}
const stop = () => { clearInterval(timer); timer = null; $("auto").textContent = "Пустить"; };
const go = i => { step = Math.max(0, Math.min(S().length - 1, i)); node = null; draw(); };
pick("routes", Object.entries(R).map(([k, r]) => [k, r[0]]), route, v => { stop(); route = v; go(0); });
$("steps").onclick = e => { const b = e.target.closest("button"); if (b) { stop(); go(+b.dataset.i); } };
$("prev").onclick = () => { stop(); go(step - 1); }; $("next").onclick = () => { stop(); go(step + 1); }; $("pos").oninput = e => { stop(); go(+e.target.value); };
$("auto").onclick = () => { if (timer) return stop(); if (step === S().length - 1) go(0); $("auto").textContent = "Остановить"; timer = setInterval(() => { if (step === S().length - 1) return stop(); go(step + 1); }, 2600); };
const nodeHit = e => { const g = e.target.closest(".nd"); if (!g) return; stop(); node = g.dataset.k; draw(); $("map").querySelector(`[data-k=${node}]`).focus({ preventScroll: true }); };
$("map").onclick = nodeHit; $("map").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); nodeHit(e); } };
$("chat").onclick = e => { const b = e.target.closest("button"); if (b) { b.parentNode.classList.remove("cut"); b.remove(); } };
go(5);

/* ---------- забывание ---------- */
rows("kinds", [
  ["<b>«Забудь этот факт»</b>", "Человек словами, Claude вызывает <code>forget</code>", "Место в памяти и строка в SQLite", "Веса коры, тексты в файлах ночей", "Нет. Можно только рассказать факт заново"],
  ["<b>Вытеснение новыми фактами</b>", "Само, во время ночей", "Ничего: средний вес связей старого факта не меняется (§149)", "Запись в блокноте. Другие факты в коре чаще побеждают", "Не проверяли. Бот до этого не доводит: каждую ночь он повторяет весь блокнот"],
  ["<b>Мало повторов у неважного</b>", "Режим «по важности»", "Ничего, связи с самого начала слабее", "Хотя бы один повтор за ночь", "Скорее да: после второй ночи с повтором факты вспоминались лучше (§110)"],
  ["<b>Молчание ниже порога</b>", "Каждый вопрос", "Ничего", "Факт на месте, но не назван", "Часто да: другим вопросом или ещё одной ночью"],
  ["<b>Новый разговор</b>", "<code>/new</code>, начало и конец сна, на сайте ещё кнопка «Забыть»", "Переписка, которую видит Claude", "Блокнот и кора", "Переписку вернуть нельзя"],
  ["<b>Полный сброс</b>", "<code>/reset</code> и кнопка «Да, стереть»", "Вся папка чата: тексты, веса, ночи, логи", "Язык и режим отладки", "Нет"]
], ["Что", "Кто", "Стирается", "Остаётся", "Вернуть?"]);
rows("holes", [
  ["Факт записан, но сна ещё не было, и начат новый разговор", "Claude не сможет его удалить", "Номер был в стёртой истории, а <code>recall</code> возвращает только факты, прошедшие сон"],
  ["Кора не узнала подсказку, оценка ниже порога", "Удаления не будет, пока факт не найдётся", "Claude не получил номер факта"],
  ["Память настроена на 6 фактов", "Поиск может вернуть и чужой факт, выбирать нужный приходится Claude", "Порог 0.0227 низкий: в калибровке 17% своих вопросов дали первым неверный факт"],
  ["Сразу после «забудь» человек спрашивает о том же", "Claude может ответить из текущей переписки", "История стирается только по <code>/new</code> или сном"],
  ["На место забытого записан новый факт", "До ночи место молчит. После ночи образ места усредняется по событиям обоих фактов", "<code>place_scores()</code> берёт все ночи, где это место проигрывалось"],
  ["Человек просит удалить личные данные", "Текст остаётся в файлах ночей и в логах до <code>/reset</code>", "<code>forget</code> эти файлы не трогает"]
], ["Ситуация", "Что будет", "Почему"]);
$("fcode").innerHTML = [
  ["Инструмент для Claude", "Описание функции читает сам Claude. По нему он понимает, что удалять можно только по просьбе человека и что номер надо взять из recall.", "llm/agent.py, forget()", `@beta_tool
def forget(memory_id: str) -> str:
    """Delete one stored memory. Use only when the user asks
    to forget something; find its id with recall first.
    …
    """
    return f"forgot {memory_id}" if service.forget(memory_id) \\
        else f"no memory with id {memory_id}"`],
  ["Сервис", "Порядок такой: проверка, таблица, модель, запись времени. Если модель упадёт с ошибкой, строка вернётся в таблицу.", "llm/memory_service.py, forget()", `def forget(self, memory_id: str) -> bool:
    …
    row = self.db.execute("SELECT rowid, * FROM memories WHERE id=?",
                          (memory_id,)).fetchone()
    if row is None:
        return False
    …
    self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
    self.db.commit()
    try:
        self.backend.forget(memory_id)
    except Exception:
        …   # строка возвращается, ошибка идёт дальше
        raise
    …
    return True`],
  ["Модель памяти", "Меняется только список мест. Кора не «разучивается»: обратного обучения нет.", "llm/backends/tinyhippo.py, forget()", `def forget(self, memory_id: str) -> None:
    """Not recalled and not replayed from now on. The learned
    weights stay; later nights teach other facts, and then their
    answers win (§149)."""
    self._save(places=[None if m and m[0] == memory_id else m
                       for m in self.places])`],
  ["Фильтр при ответе", "Здесь забывание и срабатывает. Кора может узнать вопрос, но место отвечает, только если на нём лежит тот же факт, который учила последняя ночь.", "llm/backends/tinyhippo.py, recall()", `# a place answers only for the fact that the last night replayed there
hits = [Hit(m[0], s[p]) for p, m in enumerate(self.places)
        if m and m[0] == brain["slept"][p]]`]
].map(([t, d, f, c]) => `<div><div><h3>${t}</h3><p>${d}</p><code>${f}</code></div><pre tabindex="0"><code>${esc(c)}</code></pre></div>`).join("");

/* симулятор мест */
let sim, nid;
const simStart = () => { nid = 0; sim = D.facts.map((t, i) => ({ now: { id: "f" + i, t: RU[i] }, slept: "f" + i, tr: [{ id: "f" + i, t: RU[i], n: 1, off: 0 }] })); $("simMsg").textContent = "Начало: одна ночь прошла, все факты выучены."; simDraw(); };
function simDraw() {
  rows2("sim", sim.map((p, i) => {
    const ok = p.now && p.now.id === p.slept, tr = p.tr.map(x => `${esc(x.t)}: ночей ${x.n}` + (p.now?.id === x.id ? "" : x.off ? `, без повтора ${x.off}` : ", не повторяется")).join("<br>") || "нет";
    return [i, p.now ? esc(p.now.t) : '<span class="s">пусто</span>', ok ? '<span class="yes">да</span>' : p.now ? '<span class="no">нет, ждёт ночи</span>' : '<span class="no">нет, место пустое</span>', tr, p.now ? `<button data-f="${i}">Забыть</button>` : `<button data-a="${i}">Записать новый</button>`];
  }), ["Место", "Факт", "Ответит?", "След в коре", "Действие"]);
}
for (const t of document.querySelectorAll("table.stack")) for (const r of t.tBodies[0].rows) [...r.cells].forEach((c, i) => c.dataset.l ??= t.tHead.rows[0].cells[i].textContent);      // телефон: заголовок столбца стоит в каждой строке
function rows2(id, a, h) { $(id).tBodies[0].innerHTML = a.map(r => "<tr>" + r.map((c, i) => `<td data-l="${h[i]}">${c}</td>`).join("") + "</tr>").join(""); }
$("sim").onclick = e => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.f) { const p = sim[b.dataset.f]; $("simMsg").textContent = `Забыто: ${p.now.t}. Место свободно, веса коры не изменились.`; p.now = null; }
  else {   // как в боте: факт занимает первое свободное место
    const i = sim.findIndex(p => !p.now); sim[i].now = { id: "n" + ++nid, t: "новый факт " + nid }; $("simMsg").textContent = `Записано на место ${i}: это первое свободное место. Вспомнить можно после ночи.`;
  }
  simDraw();
};
$("simNight").onclick = () => {
  const k = sim.filter(p => p.now).length; if (k < 2) { $("simMsg").textContent = plain(fmt("sleep_few", { k })); return; }
  for (const p of sim) { p.slept = p.now ? p.now.id : null; for (const t of p.tr) if (t.id === p.slept) { t.n++; t.off = 0; } else t.off++; if (p.now && !p.tr.some(t => t.id === p.slept)) p.tr.push({ id: p.now.id, t: p.now.t, n: 1, off: 0 }); }
  $("simMsg").textContent = `Ночь прошла: проиграно фактов ${k}. Забытые факты не проигрывались.`; simDraw();
};
$("simReset").onclick = simStart; simStart();

/* ---------- графики ---------- */
const SV = (id, h, f) => { const el = $(id), d = () => { const w = Math.max(300, el.clientWidth); el.setAttribute("viewBox", `0 0 ${w} ${h}`); el.innerHTML = f(w, h); }; const ro = new ResizeObserver(d); ro.observe(el); d(); };
const tx = (x, y, t, a = "start", c = "--mute", s = 13, w = 400) => `<text x="${x}" y="${y}" text-anchor="${a}" font-size="${s}" font-weight="${w}" fill="var(${c})">${t}</text>`;
const yAxis = (w, l, r, Y) => [0, .25, .5, .75, 1].map(v => `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/>` + tx(l - 8, Y(v) + 4, pct(v), "end")).join("");
SV("fg", 330, w => {
  const l = 46, r = Math.min(220, w * .42), Y = v => 24 + (1 - v) * 260, x1 = l + 14, x2 = w - r, m = i => D.forget.reduce((s, f) => s + f[i], 0) / 8;
  let h = yAxis(w, l, r, Y);
  for (const [a, b, c, t, dy] of [[1, 2, "--v", "повторяли обе ночи", -8], [5, 6, "--t", "новые, ночь 2", 10], [3, 4, "--o", "перестали повторять", 0]]) {
    for (const f of D.forget) h += `<line x1="${x1}" x2="${x2}" y1="${Y(f[a])}" y2="${Y(f[b])}" stroke="var(${c})" opacity=".25" data-tip="Сид ${f[0]}: ${pct(f[a])} → ${pct(f[b])}" stroke-width="1.5"/>`;
    h += `<line x1="${x1}" x2="${x2}" y1="${Y(m(a))}" y2="${Y(m(b))}" stroke="var(${c})" stroke-width="4"/>` + [[x1, a], [x2, b]].map(([x, i]) => `<circle cx="${x}" cy="${Y(m(i))}" r="6" fill="var(${c})" stroke="var(--pan)" stroke-width="2" data-tip="${t}: ${pct(m(i))}"/>`).join("") + tx(x2 + 14, Y(m(b)) + dy, pct(m(b)), "start", "--ink", 15, 700) + tx(x2 + 54, Y(m(b)) + dy, t, "start", "--ink", w < 420 ? 11 : 13);
  }
  return h + tx(x1, 312, "после ночи 1") + tx(x2, 312, "после ночи 2", "middle");
});
SV("wd", 220, w => {
  const X = i => 46 + i / 80 * (w - 66), Y = v => 14 + (1 - v / .1) * 160;
  return [0, .05, .1].map(v => `<line x1="46" x2="${w - 20}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/>` + tx(38, Y(v) + 4, v, "end")).join("") + `<polyline points="${D.wDev.map((v, i) => X(i) + "," + Y(v)).join(" ")}" fill="none" stroke="var(--v)" stroke-width="2.5"/>` + D.wDev.map((v, i) => i % 5 ? "" : `<circle cx="${X(i)}" cy="${Y(v)}" r="9" fill="transparent" data-tip="После ${i} событий: ${v.toFixed(3)}"/>`).join("") + [0, 20, 40, 60, 80].map(i => tx(X(i), 198, i, "middle")).join("") + tx(X(80), 215, "событий сна", "end");
});
const DOSE = [["10 фактов", [.32, .51, .74, .90], "--v"], ["12 фактов", [.21, .36, .54, .69, .84], "--v"], ["14 фактов", [.13, .20, .38, .54, .64], "--mute"], ["16 фактов", [.09, .13, .24, .33], "--mute"]];
SV("ds", 340, w => {
  const l = 46, X = i => l + 12 + i * (w - l - 112) / 4, Y = v => 20 + (1 - v) * 260;
  return yAxis(w, l, 90, Y) + DOSE.map(([t, v, c]) => `<polyline points="${v.map((y, i) => X(i) + "," + Y(y)).join(" ")}" fill="none" stroke="var(${c})" stroke-width="${c === "--v" ? 3.5 : 2}"/>` + v.map((y, i) => `<circle cx="${X(i)}" cy="${Y(y)}" r="5" fill="var(${c})" stroke="var(--bg)" stroke-width="2" data-tip="${t}, повторов ${2 ** i}: ${pct(y)}"/>`).join("") + tx(X(v.length - 1) + 10, Y(v.at(-1)) + 4, `${t}, ${pct(v.at(-1))}`.replace(" фактов", ""), "start", "--ink", 13, 600)).join("") + [1, 2, 4, 8, 16].map((n, i) => tx(X(i), 302, n, "middle")).join("") + tx(l, 326, "повторов каждого факта за ночь; у линии: число фактов и верные ответы");
});

/* ---------- код факта ---------- */
const CODE = D.codes.map(bits), CC = D.cues.map(c => bits(c.code));
$("ka").innerHTML = D.facts.map((f, i) => `<option value="${i}">${esc(RU[i])}: ${esc(f)}</option>`).join("");
$("kb").innerHTML = `<optgroup label="Фразы Claude">${D.cues.map((c, i) => `<option value="c${i}">${esc(c.cue)}</option>`).join("")}</optgroup><optgroup label="Факты">${D.facts.map((f, i) => `<option value="f${i}">${esc(f)}</option>`).join("")}</optgroup>`;
function drawCode() {
  const a = +$("ka").value, k = $("kb").value, j = +k.slice(1), A = CODE[a], Bc = k[0] === "c" ? CC[j] : CODE[j], cv = $("kc"), g = cv.getContext("2d");
  const col = ["--v", "--t", "--o", "--soft"].map(v => css(cv.parentNode, v)); let n = 0;
  g.clearRect(0, 0, 155, 78);
  for (let i = 0; i < 12005; i++) { const s = A[i] + 2 * Bc[i]; if (s === 3) n++; g.fillStyle = col[s ? s - 1 : 3]; g.fillRect(i % 155, i / 155 | 0, 1, 1); }
  $("ktext").innerHTML = `<b>${n}</b> общих клеток из 3601, это ${pct(n / 3601)}. Случайно совпало бы около 30%, или 1080 клеток.`;
  const ov = k[0] === "c" ? D.cues[j].ov : D.overlap[j];
  $("kbars").innerHTML = ov.map((v, i) => `<div><span>${RU[i]}</span><span class="tr"><i style="width:${v / 36.01}%;${i === a ? "background:var(--o)" : ""}" data-tip="${v} общих клеток"></i><u style="left:30%"></u></span><b>${pct(v / 3601)}</b></div>`).join("");
}
$("ka").value = 2; $("kb").value = "c" + Math.max(0, D.cues.findIndex(c => c.cue.startsWith("The user has an allergy")));
$("ka").onchange = $("kb").onchange = drawCode;

/* ---------- сон ---------- */
$("brain").innerHTML = `<defs><marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" fill="#ff8a55"/></marker></defs>
<path d="M20 214C8 96 150 14 316 20C452 26 516 104 512 220C512 300 420 346 270 346C120 346 30 310 20 214Z" fill="var(--pan)"/>
${[0, 9, 18].map(o => `<path d="M${462 - o} 262C${456 - o} ${112 + o} 268 ${44 + o} 150 ${98 + o * .8}C${72 + o} ${136 + o * .5} ${76 + o} ${226 - o} 150 ${222 - o}C186 ${220 - o} 206 ${212 - o * .4} 236 ${206 - o * .3}" fill="none" stroke="#e9ccff" stroke-width="7" stroke-linecap="round" stroke-dasharray="0 10.5"/>`).join("")}
${[0, 7, 14, 21].map(o => `<path d="M204 ${150 + o * .6}C284 ${122 + o} ${372 - o} ${158 + o * .5} ${372 - o} 204C${372 - o} ${246 - o * .5} 290 ${274 - o} 204 ${256 - o * .6}" fill="none" stroke="#ff9d73" stroke-width="5" stroke-linecap="round" stroke-dasharray="0 6.5"/>`).join("")}
<path d="M566 40C590 130 590 250 562 344L604 350C634 250 634 130 608 34Z" fill="#5fd6c8"/><path d="M622 32C650 130 650 250 618 352L662 358C696 250 696 130 666 26Z" fill="#c9a2ff"/>
<path d="M124 150C150 62 300 36 402 116" fill="none" stroke="#ff8a55" stroke-width="3" marker-end="url(#ar)" class="flow"/>
<path d="M472 240C500 240 530 226 574 214" fill="none" stroke="#ff8a55" stroke-width="3" marker-end="url(#ar)" class="flow"/>
<path d="M594 190L636 190" stroke="#ff8a55" stroke-width="3" stroke-dasharray="3 5" marker-end="url(#ar)"/>
${tx(404, 92, "CA1, 55 195", "start", "--ink", 16, 700)}${tx(98, 262, "CA3, 39 585", "start", "--ink", 16, 700)}${tx(276, 304, "DG, 143 990", "middle", "--ink", 16, 700)}
${tx(530, 24, "EC LII, 12 005", "middle", "--ink", 15, 700)}${tx(694, 376, "EC LV, 7 203", "end", "--ink", 15, 700)}${tx(250, 38, "вспышка", "middle", "--ink", 13)}${tx(508, 262, "×1.3", "start", "--ink", 14, 600)}`;
const HEAT = atob(D.heat); let hfact = 2;
$("hf").innerHTML = D.facts.map((f, i) => `<option value="${i}">${esc(RU[i])}</option>`).join(""); $("hf").value = 2;
const hv = (p, g, b) => HEAT.charCodeAt(p * 1120 + g * 32 + b) / 255;
function drawHeat() {
  const c = $("heat"), g = c.getContext("2d"), W = 640, H = 700; c.width = W; c.height = H; hfact = +$("hf").value;
  g.fillStyle = "#26104a"; g.fillRect(0, 0, W, H);
  for (let r = 0; r < 35; r++) for (let b = 0; b < 32; b++) { const v = Math.sqrt(hv(hfact, r, b)); g.fillStyle = `rgb(${38 + 217 * v},${16 + 224 * v},${74 + 176 * v})`; g.fillRect(b * 20, r * 20, 20, 19); }
  g.strokeStyle = "#ff8a55"; g.lineWidth = 5; g.strokeRect(6 * 20, 3, 80, H - 6);
  const own = [0, 1, 2, 3].map(k => hfact + 10 * k).filter(x => x < 35);
  $("hcap").textContent = `Активность 35 групп EC LV, среднее по 8 событиям. Строки показывают группы от 0 до 34, чем светлее, тем больше спайков. Место ${hfact} занимает группы ${own.join(", ")}. В окне обучения ярче всех группа ${hfact + 10}.`;
}
$("hf").onchange = drawHeat; $("heat").onpointermove = e => { const b = $("heat").getBoundingClientRect(), x = Math.min(31, (e.clientX - b.left) / b.width * 32 | 0), r = Math.min(34, (e.clientY - b.top) / b.height * 35 | 0); showTip(e, `Группа ${r}, ${x * 5}–${x * 5 + 5} мс: ${(hv(hfact, r, x) * D.heatMax).toFixed(2)} спайка на клетку`); };
const av = i => D.ownActive.reduce((s, x) => s + x[i], 0) / 10;
$("own").textContent = pct(av(0)); $("oth").textContent = pct(av(1)); $("lim").textContent = (D.wLimit * 100).toFixed(1).replace(".", ",") + "%";

const ROUNDS = { 6: 8, 10: 8, 12: 16 }, IMP0 = [.6, .8, .95, .5, .5, .5, .4, .7, .6, .4, .5, .3], NAMES = [...RU, "номер шкафчика", "книга «Моби Дик»"];
let nsize = 10, nmode = "importance", imp = [...IMP0];
function replayOrder(w, rounds) {
  const n = w.map(() => 1);
  for (let k = 0; k < (rounds - 1) * n.length; k++) { let b = 0; for (let i = 1; i < n.length; i++) if (36 ** w[i] / n[i] > 36 ** w[b] / n[b]) b = i; n[b]++; }
  return n.flatMap((c, i) => Array.from({ length: c }, (_, e) => [(e + .5) / c, i])).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(x => x[1]);
}
function drawNight(rebuild) {
  const k = +$("nk").value, r = ROUNDS[nsize], o = replayOrder(imp.slice(0, k).map(v => nmode === "equal" ? .5 : v), r), n = o.length;
  $("nkv").textContent = `${k} из ${nsize}`;
  $("nsum").innerHTML = `${k} × ${r} = <b>${n} событий</b>, ночь около <b>${Math.max(1, Math.round((n * 8 + 120) / 60))} мин</b>.`;
  if (rebuild) $("sched").innerHTML = o.length && Array.from({ length: k }, (_, i) => `<div><span>${NAMES[i]}</span><input type="range" id="im${i}" min="0" max="1" step="0.05" value="${nmode === "equal" ? .5 : imp[i]}" ${nmode === "equal" ? "disabled" : ""} aria-label="Важность: ${NAMES[i]}"><span class="ev"></span><b></b></div>`).join("");
  [...$("sched").children].forEach((d, i) => { d.children[2].innerHTML = o.map((x, t) => x === i ? `<i style="left:${t / n * 100}%;width:max(2px,${85 / n}%)"></i>` : "").join(""); d.children[3].textContent = o.filter(x => x === i).length; d.children[1].dataset.tip = "Важность " + d.children[1].value; });
}
pick("nsz", [[6, "6 фактов"], [10, "10 фактов"], [12, "12 фактов"]], 10, v => { nsize = +v; $("nk").max = v; $("nk").value = v; drawNight(1); });
pick("nmd", [["equal", "Поровну"], ["importance", "По важности"]], nmode, v => { nmode = v; drawNight(1); });
$("nk").oninput = () => drawNight(1); $("sched").oninput = e => { imp[+e.target.id.slice(2)] = +e.target.value; drawNight(); }; drawNight(1);

/* ---------- вопрос ---------- */
const KINDS = {
  direct: ["Прямые", "Вопросы о записанном факте другими словами. Разговор из демо §139, ответы Claude на английском."],
  one: ["Косвенная связь", "Факт не назван, его надо угадать по ситуации: аптека ведёт к аллергии, четверг ведёт к урокам."],
  two: ["Связь двух фактов", "Для ответа нужны сразу два факта, а память ищет каждый отдельно."],
  none: ["Не говорили", "Правильный ответ здесь: «не помню»."]
};
let pkind = "one", pi = 0;
const list = () => D.presets.filter(p => p.kind === pkind), over = s => s.map((v, i) => [v, i]).filter(x => x[0] >= .044).sort((a, b) => b[0] - a[0]).slice(0, 3);
function drawPreset(chips) {
  const L = list(), p = L[pi];
  $("pkd").textContent = KINDS[pkind][1];
  if (chips) {
    $("pq").innerHTML = L.map((x, i) => `<button data-i="${i}" aria-pressed="${i === pi}">${esc(x.q)}</button>`).join("");
    $("pc").innerHTML = p.cues.map((c, i) => `<option value="${i}">Фраза Claude: ${esc(c.cue)}</option>`).join("") + (p.raw ? `<option value="raw">Сам вопрос: ${esc(p.en)}</option>` : "");
    const got = [...new Set(p.cues.flatMap(c => over(c.s).map(h => h[1])))];
    $("ptext").innerHTML = `<div class="qq">${esc(p.q)}</div><div class="ans">${esc(p.a.replace(/\*\*/g, ""))}</div><p><b>Память вернула:</b> ${got.length ? got.map(i => RU[i]).join(", ") : "ничего"}.</p><p><b>Нужно было:</b> ${p.want.length ? p.want.map(i => RU[i]).join(", ") : "промолчать"}.</p>`;
  }
  const raw = $("pc").value === "raw", s = raw ? p.raw : p.cues[$("pc").value].s, Z = 40, sc = v => v / .13 * 60;
  $("cbars").innerHTML = s.map((v, i) => `<div><span>${p.want.includes(i) ? `<b>${RU[i]}</b>` : RU[i]}</span><span class="tr">${v >= 0 ? `<i style="left:${Z}%;width:${sc(v)}%${v >= .044 ? ";background:var(--o)" : ""}"></i>` : `<i class="neg" style="left:${Z - Math.min(Z, sc(-v))}%;width:${Math.min(Z, sc(-v))}%"></i>`}<u style="left:${Z + sc(.044)}%"></u></span><b>${v.toFixed(3)}</b></div>`).join("");
  $("pcap").textContent = "Оценка каждого факта: корреляция ответа EC LV с его образом из сна. Черта показывает порог 0.044, жирным выделен нужный факт.";
}
pick("pk", Object.entries(KINDS).map(([k, v]) => [k, v[0]]), pkind, v => { pkind = v; pi = 0; drawPreset(1); });
$("pq").onclick = e => { const b = e.target.closest("button"); if (b) { pi = +b.dataset.i; drawPreset(1); $("pq").children[pi].focus({ preventScroll: true }); } };
$("pc").onchange = () => drawPreset();
{ // сводка: каждая пара «вопрос, нужный факт»
  const best = (p, i) => Math.max(...p.cues.map(c => over(c.s).some(h => h[1] === i) ? c.s[i] : Math.min(c.s[i], .0439))), P0 = D.presets.filter(p => p.raw && p.want.length), P = P0.flatMap(p => p.want.map(i => [p, i, best(p, i), p.raw[i]]));
  const cell = v => v >= .044 ? `<span class="yes">да</span>, ${v.toFixed(3)}` : `<span class="no">нет</span>, ${v.toFixed(3)}`;
  rows2("ptab", P.map(([p, i, a, b]) => [esc(p.q), RU[i], cell(a), cell(b)]), ["Вопрос", "Факт", "Claude", "Без Claude"]);
  $("psum").innerHTML = `Нужный факт нашёлся в <b>${P.filter(x => x[2] >= .044).length} из ${P.length}</b> случаев через фразу Claude и в <b>${P.filter(x => x[3] >= .044).length} из ${P.length}</b>, когда коре показали сам вопрос. На ${P0.filter(p => p.cues.some(c => over(c.s).some(h => !p.want.includes(h[1])))).length} из ${P0.length} таких вопросов память вернула не тот факт. Косвенные связи она находит редко. Вероятная причина: Claude не знает факта заранее и пишет общую фразу, а её код слабо похож на код факта. На вопрос о кино в четверг он искал «планы на вечер четверга», а записаны уроки виолончели.`;
}
drawPreset(1);
const THR = { 6: .0227, 10: .044, 12: .0385 }; let tn = 10;
const share = (a, t, n) => a.filter(v => v >= t).length / n;
function drawThr() {
  const c = D.calib[tn], t = +$("th").value, q = c.ok.length + c.wrong.length;
  $("thv").textContent = t.toFixed(4);
  $("tb").innerHTML = [["верный факт", share(c.ok, t, q), "--v"], ["чужой факт первым", share(c.wrong, t, q), "--o"], ["ответ на постороннее", share(c.off, t, c.off.length), "--o"]].map(([n, v, k]) => `<div><span>${n}</span><span class="tr"><i style="width:${v * 100}%;background:var(${k})"></i></span><b>${pct(v)}</b></div>`).join("");
  $("tnote").textContent = `Бот использует ${THR[tn]}: порог подобран на этих же вопросах, поэтому в новом разговоре результат может быть хуже. Вопросов: ${q} своих и ${c.off.length} посторонних.`;
  $("ts").dispatchEvent(new Event("redraw"));
}
const drawTs = () => {
  const el = $("ts"), w = Math.max(300, el.clientWidth), c = D.calib[tn], t = +$("th").value, X = v => 12 + v / .12 * (w - 28);
  el.setAttribute("viewBox", `0 0 ${w} 330`);
  const lane = (a, y, col, n) => { const s = {}; return tx(12, y - 44, n, "start", "--ink", 14, 600).replace("<text", '<text paint-order="stroke" stroke="var(--bg)" stroke-width="5"') + [...a].sort((p, q) => p - q).map(v => { const b = Math.round(X(v) / 12), k = s[b] = (s[b] ?? -1) + 1; return `<circle cx="${X(v)}" cy="${y - k * 12}" r="5" fill="var(${col})" opacity="${v >= t ? 1 : .32}" data-tip="Оценка ${v.toFixed(3)}"/>`; }).join("") + `<line x1="12" x2="${w - 16}" y1="${y + 10}" y2="${y + 10}" stroke="var(--line)"/>`; };
  el.innerHTML = `<line x1="${X(t)}" x2="${X(t)}" y1="14" y2="284" stroke="var(--ink)" stroke-width="2"/>` + lane(c.ok, 84, "--v", "Свои вопросы, первым верный факт") + lane(c.wrong, 176, "--o", "Свои вопросы, первым чужой факт") + lane(c.off, 268, "--o", "Посторонние вопросы") + [0, .04, .08, .12].map(v => tx(X(v), 304, v, v === .12 ? "end" : v ? "middle" : "start")).join("") + tx(w - 16, 324, "оценка", "end");
};
$("ts").addEventListener("redraw", drawTs); const tro = new ResizeObserver(drawTs); tro.observe($("ts"));
pick("tsz", [[6, "6 фактов"], [10, "10 фактов"], [12, "12 фактов"]], 10, v => { tn = +v; $("th").value = THR[tn]; drawThr(); });
$("th").value = .044; $("th").oninput = drawThr; drawThr();

/* ---------- таблицы ---------- */
rows("thr", [
  ["Главный цикл asyncio", "Принимает сообщения, рисует кнопки, показывает «печатает»", "<code>bot.py</code>"],
  ["Рабочий поток на каждый ход", "Ждёт Claude и кору", "<code>asyncio.to_thread(talk)</code>"],
  ["Поток ночей, один на бота", "Проводит ночи по очереди и сообщает о конце в главный цикл", "<code>Nights._work</code>"],
  ["Задача прогресса на каждый сон", "Раз в минуту читает лог", "<code>show_progress</code>"],
  ["Отдельные процессы", "Кодировщик, ночь, расчёт весов, вопрос к коре", "<code>subprocess</code>"]], ["Поток", "Что делает", "Код"]);
rows("lck", [
  ["<code>c.lock</code>", "Одно действие чата за раз: ответ, /sleep, /new, сброс", "Второе сообщение ждёт. На /sleep, /new и сброс бот сразу отвечает, что занят"],
  ["<code>~/gpu.lock</code>", "Одна задача на GPU", "Ночи и вопросы всех чатов, не дольше часа"],
  ["<code>Nights.cv</code>", "Очередь ночей", "Поток ночей, пока очередь пуста"],
  ["<code>backend._lock</code>", "Запись state.json", "Вторая запись того же чата"],
  ["Проверка <code>position()</code>", "Во время сна чат не пускает реплики к Claude", "Никто: бот сразу отвечает, что спит"]], ["Замок", "Что защищает", "Кто ждёт"]);
$("tl").innerHTML = [["антибиотики", 29.5], ["корм для Бруно", 29.0], ["имя брата, не говорили", 14.1], ["запись факта, для сравнения", 1.4]].map(([t, v]) => `<div><span>${t}</span><span class="tr"><i style="width:${v / 30 * 100}%"></i></span><b>${String(v).replace(".", ",")} с</b></div>`).join("");
rows("fl", [
  ["<code>settings.json</code>", "Язык, размер, режим, отладка", "Chat.save", "меньше 1 КБ", "не меняется", "остаются язык и отладка"],
  ["<code>memory.db</code>", "Тексты фактов, номера, важность, время вызовов", "MemoryService", "десятки КБ", '<span class="no">строка удалена, байты остаются</span>', '<span class="yes">удалён</span>'],
  ["<code>state.json</code>", "Места с текстами фактов, последняя ночь, флаги модели", "BoxBackend", "3 КБ", '<span class="yes">место пустое, текста нет</span>', '<span class="yes">удалён</span>'],
  ["<code>night{k}_facts.json</code>, <code>_texts.json</code>", "Тексты фактов этой ночи", "_sleep", "2 КБ", '<span class="no">текст остаётся</span>', '<span class="yes">удалены</span>'],
  ["<code>night{k}_codes*.json</code>", "Номера клеток каждого факта", "make_ec_codes.py", "2 × 219 КБ", '<span class="no">остаются</span>', '<span class="yes">удалены</span>'],
  ["<code>night{k}.log</code>", "Лог симуляции с текстами фактов", "replay_scaled.py", "18 КБ", '<span class="no">текст остаётся</span>', '<span class="yes">удалён</span>'],
  ["<code>night{k}.h5</code>", "Спайки EC LII и EC LV за ночь", "night_box.py", "9,9 МБ", '<span class="no">остаётся</span>', '<span class="yes">удалён</span>'],
  ["<code>learned{k}.h5</code>", "Выученные веса после ночи k и спайки. Хранятся последние четыре", "join_nights.py", "32,8 МБ", '<span class="no">остаётся</span>', '<span class="yes">удалён</span>'],
  ["<code>reference{k}_*</code>", "Ответы коры на 12 посторонних вопросов", "cortex_probe.py", "4,9 МБ", "не связано с фактом", '<span class="yes">удалены</span>'],
  ["<code>question_*</code>", "Последняя подсказка Claude и ответ коры", "cortex_probe.py", "4,3 МБ", "заменит следующий вопрос", '<span class="yes">удалены</span>']
], ["Файл", "Внутри", "Кто пишет", "Размер", "После «забудь»", "После /reset"]);
const q = (k, p) => esc(plain(fmt(k, p)).split("\n")[0]);
rows("cm", [
  ["<b>Обычный текст</b>", q("need_setup"), "Идёт к Claude. Если GPU занят чужой ночью и у чата уже была ночь, бот предупредит", q("asleep", { p: 0 }), q("asleep", { p: 58 })],
  ["<b>/start</b>, <b>/lang</b>", "Язык, приветствие, выбор размера", "Язык, приветствие, список команд", "То же, сон не прерывается", "То же, сон не прерывается"],
  ["<b>/sleep</b>", q("need_setup"), "Меньше 2 фактов: отказ. Иначе ночь встаёт в очередь", q("sleep_already"), q("sleep_already")],
  ["<b>/facts</b>", q("need_setup"), "Список: ✅ выучено, ⏳ ждёт сна", "Тот же список", "Тот же список, новые факты ещё ⏳"],
  ["<b>/status</b>", "Блокнот «0 из –», занят ли GPU", "Сколько записано и выучено, занят ли GPU", "Номер в очереди и ожидание", "Процент ночи"],
  ["<b>/new</b>", "Отвечает, стирать нечего", "Стирает переписку, память остаётся", "Уже стёрта при /sleep", "Уже стёрта при /sleep"],
  ["<b>/sleep, /new, сброс</b>, пока Claude отвечает", "Не бывает", q("busy"), "Не бывает: во сне Claude не отвечает", "Не бывает: во сне Claude не отвечает"],
  ["<b>/debug</b>", "Включает или выключает", "Включает или выключает", "Включает или выключает", "Включает или выключает"],
  ["<b>/reset</b>, кнопка «Да»", "Создаёт пустую папку заново", "Стирает всё", q("sleep_already"), q("sleep_already")],
  ["<b>/help</b>", "Список команд", "Список команд", "Список команд", "Список команд"],
  ["<b>Старые кнопки размера и режима</b>", "Работают", "Молча игнорируются", "Молча игнорируются", "Молча игнорируются"]
], ["Действие", "Не настроен", "Не спит", "Ждёт в очереди", "Спит"]);
rows("rs", [
  ["<b>Бот открыт для всех</b>", "Любой, кто найдёт бота, тратит ключ Claude и время GPU. Списка разрешённых чатов в коде нет", "<code>bot.py, chat_of()</code>"],
  ["<b>«Забудь» не удаляет текст с диска</b>", "Факт остаётся в файлах ночей, логе и байтах SQLite до /reset", "<code>tinyhippo.py, forget()</code>"],
  ["<b>Факт, который ещё не спал, нельзя удалить после /new</b>", "У Claude нет номера факта. Помогает ночь, а потом «забудь», или /reset", "<code>tinyhippo.py, recall()</code>"],
  ["<b>Очередь ночей теряется при перезапуске</b>", "Факты останутся ⏳, человеку надо снова отправить /sleep. Бот об этом не предупредит", "<code>memory.py, Nights</code>"],
  ["<b>Пороги подобраны на фактах самих демо</b>", "На других фактах и сидах они не проверены. На 6 фактах порог пропускает четверть посторонних вопросов", "<code>memory.py</code>, §139"],
  ["<b>Два текста нигде не используются</b>", "<code>btn_setup</code> и <code>box_down</code>. О недоступном GPU бот скажет общей ошибкой", "<code>texts.py</code>"]
], ["Что", "К чему ведёт", "Где"]);

const WHEN = { pick_lang: "/start, /lang", welcome: "после выбора языка", expect: "после приветствия", pick_size: "память не настроена, после /reset", pick_mode: "после выбора размера", ready: "память создана", need_setup: "память не настроена", stored: "Claude записал факт", full: "занято последнее место", not_slept: "после recall, если есть факты без сна", sleep_again: "вторая и следующие ночи", tip_more_sleep: "после пробуждения", sleep_few: "/sleep, меньше 2 фактов", sleep_already: "/sleep или сброс во время сна", sleep_start: "/sleep", sleep_queue: "спит другая память", progress_wait: "до первого события", progress: "раз в минуту", progress_end: "симуляция закончена", busy: "/sleep, /new или сброс, пока Claude отвечает", mean: "режим «по важности», в сообщении ready", asleep: "текст во время сна", awake: "ночь закончена", sleep_error: "ночь упала", gpu_busy: "вопрос во время чужой ночи", cortex_hit: "с /debug, факт найден", cortex_none: "с /debug, ничего не найдено", took: "с /debug", facts_head: "/facts", facts_empty: "/facts, пусто", facts_note: "/facts, внизу", status_sleep: "/status во сне", status_queue: "/status в очереди", status_free: "/status", new: "/new", debug_on: "/debug", debug_off: "/debug", reset_ask: "/reset", reset_done: "сброс подтверждён", reset_cancel: "сброс отменён", error: "ошибка в ходе разговора", help: "/help", btn_setup: "не используется", box_down: "не используется" };
function drawMsgs() { const s = $("ms").value.trim().toLowerCase(), a = Object.entries(T).filter(([k, v]) => (k + plain(v) + (WHEN[k] || "")).toLowerCase().includes(s)); $("msgs").innerHTML = a.map(([k, v]) => `<details><summary><code>${k}</code> <span class="s">${WHEN[k] || "часть другого сообщения"}</span></summary><div>${v}</div></details>`).join("") || "<p>Ничего не найдено. Попробуйте другое слово.</p>"; }
$("ms").oninput = drawMsgs; drawMsgs();

const paint = () => { drawCode(); drawHeat(); }; paint();
const mo = new MutationObserver(paint); mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
window.V = { $, D, T, esc, pct, css, showTip, pick, N, box, pts, ZONES, RY, CW, BH, stop, draw };   // для tech_live.js
}
