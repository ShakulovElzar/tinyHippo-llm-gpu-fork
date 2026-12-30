{
const $ = i => document.getElementById(i), D = window.D;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pick = (id, opts, cur, cb) => { $(id).innerHTML = opts.map(([v, t]) => `<button type="button" data-v="${v}" aria-pressed="${v == cur}">${t}</button>`).join(""); $(id).onclick = e => { const b = e.target.closest("button"); if (!b) return; for (const x of $(id).children) x.setAttribute("aria-pressed", x === b); cb(b.dataset.v); }; };
const N = 12005, ON = 3601, W = 155, BLUE = "#2450c8", ORANGE = "#ee7411", BOTH = "#8a2f86";
const bits = b => { const s = atob(b), o = new Uint8Array(N); for (let i = 0; i < N; i++) o[i] = s.charCodeAt(i >> 3) >> (7 - (i & 7)) & 1; return o; };
const same = (a, b) => { let n = 0; for (let i = 0; i < N; i++) n += a[i] & b[i]; return n; };
const num = v => String(v).replace(".", ","), many = (n, a, b, c) => n % 10 === 1 && n % 100 !== 11 ? a : n % 10 > 1 && n % 10 < 5 && (n % 100 < 10 || n % 100 > 20) ? b : c;
const DEMO = ["Ты недавно переехал в Лиссабон", "Сестра Клара выходит замуж 14 июня в Порту", "У тебя аллергия на пенициллин", "Бруно ест только корм с лососем", "По четвергам у тебя уроки виолончели", "Твоя любимая команда «Бенфика»", "На работу ты ездишь на красной «Веспе»", "Бабушке Розе 3 августа исполнится 90", "В марте ты бежишь полумарафон", "Ты терпеть не можешь кинзу"];
const L = { st: null, msgs: [], steps: [], look: {}, night: null, heat: null, online: false };
const demo = t => DEMO[D.facts.indexOf(t)];
const name = t => demo(t) || L.look[t]?.ru || t;

/* ---------- рисунки ---------- */
const NET = () => `<svg viewBox="0 0 840 350" style="width:100%" role="img" aria-label="Связи от клеток фразы к группам клеток, по одной группе на факт"></svg>`;
/* из чего состоит модель: основные клетки каждого отдела */
const PARTS = [["Вход коры", "принимает фразу", 12005], ["Зубчатая извилина", "гиппокамп", 143990], ["CA3", "гиппокамп, повторяет факты", 39585], ["CA1", "гиппокамп, передаёт коре", 55195], ["Выход коры", "отвечает на вопросы", 7203]];
const parts = () => `<div class="bars">${PARTS.map(([a, b, n]) => `<div><span><b>${a}</b><small>${b}</small></span><i style="width:${n / 143990 * 100}%"></i><span>${n.toLocaleString("ru")}</span></div>`).join("")}</div>`;
const START = `<ol class="flow"><li><b>Ты рассказываешь</b>Claude записывает факт одной фразой.</li><li><b>Фраза включает клетки</b>У каждой фразы свой набор из 3 601 клетки.</li><li><b>Память спит</b>Гиппокамп повторяет факты, кора на них учится.</li><li><b>Ты спрашиваешь</b>Кора узнаёт похожий набор клеток. Если не узнаёт, бот говорит «не помню».</li></ol>`;

/* карта клеток: слева увеличенный кусочек, справа все клетки. A синим, B оранжевым, общие фиолетовым */
const PC = 24, PR = 13;
const lens = (id, cap = "Все клетки. Красная рамка показывает увеличенный кусочек.") => `<div class="lens"><figure><canvas id="${id}p" role="img" aria-label="Увеличенный кусочек карты клеток"></canvas></figure><figure><canvas id="${id}f" role="img" aria-label="Все клетки"></canvas><figcaption>${cap}</figcaption></figure></div>`;
function sheet(id, A, B, anim) {
  const p = $(id + "p"), f = $(id + "f"); if (!p) return;
  const s = 40; p.width = PC * s; p.height = PR * s; f.width = W * 5; f.height = 78 * 5;
  const g = p.getContext("2d"), h = f.getContext("2d"), t0 = performance.now(), ord = i => (i * 7919 % N) / N;
  const frame = t => {
    if (!p.isConnected) return; const q = anim ? Math.min(1, (t - t0) / 1500) : 1;
    g.fillStyle = h.fillStyle = "#fff"; g.fillRect(0, 0, p.width, p.height); h.fillRect(0, 0, f.width, f.height);
    g.strokeStyle = "#bfd6ee"; g.lineWidth = 2; g.beginPath(); for (let c = 0; c <= PC; c++) { g.moveTo(c * s, 0); g.lineTo(c * s, PR * s); } for (let r = 0; r <= PR; r++) { g.moveTo(0, r * s); g.lineTo(PC * s, r * s); } g.stroke();
    for (let i = 0; i < N; i++) {
      if (ord(i) > q) continue; const a = A?.[i], b = B?.[i]; if (!a && !b) continue; const r = i / W | 0, c = i % W;
      h.fillStyle = a && b ? BOTH : a ? BLUE : ORANGE; h.fillRect(c * 5, r * 5, 4.4, 4.4);
      if (r < PR && c < PC) { g.fillStyle = h.fillStyle; g.fillRect(c * s + 3, r * s + 3, s - 6, s - 6); }
    }
    h.strokeStyle = "#d8262c"; h.lineWidth = 5; h.strokeRect(2.5, 2.5, PC * 5, PR * 5);
    if (q < 1) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
function mini(cv, A) { cv.width = 20 * 14; cv.height = 6 * 14; const g = cv.getContext("2d"); g.fillStyle = "#fff"; g.fillRect(0, 0, cv.width, cv.height); g.strokeStyle = "#d7e6f5"; g.beginPath(); for (let c = 0; c <= 20; c++) { g.moveTo(c * 14, 0); g.lineTo(c * 14, 84); } for (let r = 0; r <= 6; r++) { g.moveTo(0, r * 14); g.lineTo(280, r * 14); } g.stroke(); if (A) for (let r = 0; r < 6; r++) for (let c = 0; c < 20; c++) if (A[r * W + c]) { g.fillStyle = BLUE; g.fillRect(c * 14 + 1, r * 14 + 1, 12, 12); } }
const waffle = (k, t) => { const n = Math.round(k / ON * 100); return `<div><div class="waf" role="img" aria-label="${n} из 100">${Array.from({ length: 100 }, (_, i) => `<i class="${i < n ? "y" : ""}"></i>`).join("")}</div><div><b>${n} из 100</b>${t}</div></div>`; };

/* насколько отозвался каждый факт. rows: [имя, оценка, что с ним: "hit" вернулся к Claude, "many" выше порога, но не вошёл в лучшие, "off" записи уже нет] */
const SAYS = { hit: "назвала", many: "не вошёл в лучшие", off: "записи нет" };
function race(el, rows, thr) {
  const max = Math.max(thr * 1.6, ...rows.map(r => r[1])), x = v => Math.max(0, v) / max * 88;
  el.innerHTML = `<div class="race"><div class="head"><span></span><span class="tr"><b style="left:${x(thr)}%">порог</b></span></div>${rows.map(([n, v, how]) => `<div class="${v < thr ? "" : how === "hit" ? "hit" : "off"}"><span>${esc(n)}</span><span class="tr"><i data-w="${x(v)}"></i><u style="left:${x(thr)}%"></u><em style="left:${x(v)}%">${v >= thr ? SAYS[how] : ""} <span class="l2">${num(v.toFixed(3))}</span></em></span></div>`).join("")}</div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => el.querySelectorAll("i").forEach(i => i.style.width = i.dataset.w + "%")));
}

/* связи: слева клетки факта, справа команды ответа */
const PHONE = matchMedia("(max-width:760px)"); PHONE.onchange = () => { show(true); links(); };
function net(el, teams, hot, wide, opt = {}) {
  const X = PHONE.matches ? 190 : 530, k = (X - 46) / 484; el.setAttribute("viewBox", `0 0 ${X + 310} 350`);
  const ly = i => 44 + i * 31, ry = i => 30 + (i + .5) * 310 / teams.length, cut = t => t.length > 31 ? t.slice(0, 30) + "…" : t; let h = "";
  for (let i = 0; i < 10; i++) teams.forEach((e, j) => { h += `<path d="M36 ${ly(i)}C${36 + 184 * k} ${ly(i)} ${36 + 284 * k} ${ry(j)} ${X - 10} ${ry(j)}" fill="none" stroke="${j === hot ? opt.col || BLUE : "#c3cedd"}" stroke-width="${wide(j, i)}" opacity="${j === hot ? .75 : .5}"${j === hot && opt.move ? ' stroke-dasharray="10 8"><animate attributeName="stroke-dashoffset" from="36" to="0" dur=".8s" repeatCount="indefinite"/></path>' : "/>"}`; });
  for (let i = 0; i < 10; i++) h += `<rect x="14" y="${ly(i) - 11}" width="22" height="22" fill="${opt.col || BLUE}"/>`;
  teams.forEach((e, j) => { const c = j === hot ? opt.col || BLUE : "#fff"; h += `<circle cx="${X}" cy="${ry(j)}" r="9" fill="${c}" stroke="${j === hot ? c : "#9fb2c9"}" stroke-width="2"/><text x="${X + 20}" y="${ry(j) + 5}" font-size="16" fill="#22262e"${j === hot ? ' font-weight="700"' : ""}>${esc(cut(e))}</text>`; });
  el.innerHTML = h + `<g font-size="15" fill="#5b6472"><text x="14" y="18">${opt.left || "Клетки факта"}</text><text x="${X - 10}" y="18">Группы коры, по одной на факт</text></g>`;
}

/* ---------- рассказ о последнем сообщении ---------- */
const noteHtml = (t, cls = "", sub = "") => `<div class="note ${cls}"><b>${esc(name(t))}</b>${sub ? `<small>${sub}</small>` : ""}</div>`;
const place = t => L.st?.places?.findIndex(p => p.text === t);
const T = (a, b, c) => `<p>${a}</p>${b ? `<p class="l2">${b}</p>` : ""}${c ? `<p class="l3">${c}</p>` : ""}`;
const mdown = s => esc(s).replace(/\*\*(.+?)\*\*/g, "$1").replace(/^[-*] /gm, "• ");
function story() {
  const S = L.steps, n = L.night;
  if (L.st?.night != null || S.some(e => e.key === "awake" || e.key === "sleep_error")) return sleepStory(S, n);
  const me = S.find(e => e.kind === "msg" && e.who === "me"); if (!me) return [];
  const out = [], stored = S.filter(e => e.step === "stored"), forgot = S.filter(e => e.step === "forgot"), tries = [], ans = S.filter(e => e.kind === "msg" && e.who === "bot" && !e.key).at(-1), err = S.find(e => e.key === "error" || e.key === "asleep");
  for (const e of S) { if (e.step === "cue") tries.push({ cue: e.text }); else if (tries.length && ["code", "scores"].includes(e.kind)) tries.at(-1)[e.kind] = e; else if (tries.length && e.step === "hits") tries.at(-1).hits = e; else if (tries.length && e.step === "failed" && e.what === "search") tries.at(-1).failed = 1; }
  if (err) return [];
  if (me.key !== "drop") out.push({ k: "said", s: "Ты написал", t: "Ты написал сообщение", pic: el => el.innerHTML = `<div class="say">${esc(me.text)}</div>`, x: T("Его прочитал Claude, программа, которая умеет разговаривать. Но сам он ничего о тебе не помнит. Помнит другая часть бота: модель мозга.", "Claude может сделать три вещи: записать факт, спросить память или вычеркнуть факт. Он сам решает, что нужно.", `Модель <code>${L.st?.model}</code>, инструменты <code>remember</code>, <code>recall</code>, <code>forget</code>. В истории только текущий разговор: после сна и после «Нового чата» она пустая.`) });
  tries.forEach((a, i) => {
    const more = i ? "Ещё одна записка" : "Claude пишет записку для памяти";
    out.push({ k: "cue" + i, s: i ? "Ещё записка" : "Записка", t: more, pic: el => el.innerHTML = noteHtml(a.cue, "", esc(a.cue)), x: i ? T("Claude решил спросить память ещё раз, другими словами. Так больше шансов вспомнить.") : T("Длинный разговор памяти не понять. Поэтому Claude сжимает вопрос в одну короткую фразу.", "Фраза похожа на сам факт, только без ответа. Чем ближе она по смыслу, тем легче вспомнить. Память работает по-английски, перевод добавлен для тебя.", "<code>recall(cue)</code>. Фразы в стиле факта дают более высокие оценки, чем ключевые слова (§139).") });
    if (a.failed) { out.push({ k: "fail" + i, s: "Сбой", t: "Поиск не сработал", pic: el => el.innerHTML = noteHtml(a.cue, "", "ответа нет: ошибка программы"), x: T("В программе случилась ошибка, и память эту записку не проверила. Это не значит, что факта нет. Спроси ещё раз.") }); return; }
    if (a.hits && !a.hits.nights) { out.push({ k: "early" + i, s: "Ещё не спал", t: "Память ещё ни разу не спала", pic: el => el.innerHTML = START, x: T("Факты записаны, но ещё не выучены, поэтому вспоминать пока нечего. Отправь её спать.") }); return; }
    if (a.code && !i) {
      out.push({ k: "cells" + i, s: "Клетки", t: "Записка включает свой набор клеток", pic: el => {
        const ov = a.code.overlap, best = ov.indexOf(Math.max(...ov.map(v => v ?? 0))), rest = ov.filter((v, j) => v != null && j !== best), bt = taught(a.code, best);
        el.innerHTML = lens("s", "Все клетки: синие включает факт, оранжевые включает записка, фиолетовые общие.") + `<div class="cmp">${waffle(ov[best], ` клеток факта «${esc(name(bt))}» включила и записка`)}${rest.length ? waffle(rest.reduce((x, y) => x + y, 0) / rest.length, " у остальных фактов в среднем") : ""}</div>`; sheet("s", bits(a.code.facts[best]), bits(a.code.cells), 1); },
        x: T("Каждый квадратик изображает нервную клетку. Любая фраза включает свой набор клеток. Если две фразы похожи по смыслу, у них много общих клеток.", "Слов внутри модели нет, есть только этот набор. У случайной фразы совпало бы около 30 клеток из 100.", "Клетки входа коры (EC LII): 12 005, включается 3 601. Текст → <code>all-MiniLM-L6-v2</code> → случайная матрица → 30% самых сильных. Порядок клеток на картинке ничего не значит.") });
      out.push({ k: "ask" + i, s: "Кора думает", t: a.scores ? "Клетки посылают сигналы в кору" : "Кора вспоминает", pic: el => {
        const pl = L.st.places.map((p, j) => [j, taught(a.scores || a.code, j)]).filter(p => p[1]), top = a.scores ? pl.findIndex(p => p[0] === a.scores.s.indexOf(Math.max(...a.scores.s.map(v => v ?? -1)))) : -1;
        el.innerHTML = `${NET()}${a.scores ? "" : `<span class="wait">Кора слушает сигналы, это занимает секунд пятнадцать</span>`}`; net(el.firstChild, pl.map(p => name(p[1])), top, j => j === top ? 4 : 1.2, { left: "Клетки записки", col: ORANGE, move: 1 }); },
        x: T(`Включённые клетки посылают сигналы дальше. Во сне кора научилась отвечать на каждый факт своей группой клеток.${a.scores ? " Выделена группа факта с самой высокой оценкой. Верный ли это факт, пока неизвестно." : ""}`, "Эти клетки включают 8 раз подряд, потому что они срабатывают немного случайно, как настоящие. Гиппокамп в этот момент отключён, вспоминает только кора.", "EC LII → EC LV, 1 440 600 связей. <code>cortex_probe.py</code>, 8 показов с новым шумом. Толщина линий на картинке условная.") });
    }
    if (a.scores) {
      const e = a.scores, won = e.back, closed = e.s.some((v, j) => v != null && !e.open[j] && v >= e.thr);
      out.push({ k: "race" + i, s: won.length ? "Назвала" : "Молчит", t: won.length ? "Память назвала факты" : "Память молчит", pic: el => race(el, e.s.map((v, j) => { const t = taught(e, j); return v == null || !t ? 0 : [name(t), v, e.back.includes(j) ? "hit" : e.open[j] ? "many" : "off"]; }).filter(Boolean), e.thr),
        x: T(won.length ? `Память вернула: ${won.map(j => `«${esc(name(taught(e, j)))}»`).join(", ")}. ${won.length > 1 ? "Подходят ли они к вопросу, решает Claude." : "Подходит ли он к вопросу, решает Claude."}` : closed ? "Кора узнала эти клетки, но этот факт ты попросил забыть. Записи нет, поэтому ответа не будет." : tries.slice(0, i).some(p => p.hits?.texts.length) ? "На эту записку ни один факт не отозвался достаточно сильно. Другая записка уже вернула факт. Подходит ли он, решает Claude." : "Ни один факт не отозвался достаточно сильно. Лучше честно сказать «не помню», чем придумать.", `Ответ коры сравнивают с тем, как она отвечала на каждый факт во сне. Чем больше похоже, тем длиннее полоска. К Claude уходят факты, у которых полоска дошла до порога, но не больше ${e.k} лучших.`, `Оценка: корреляция ответа EC LV (0–120 мс, минус средний ответ на 12 посторонних вопросов) с образом факта из сна (30–50 мс). Порог ${e.thr}. У отрицательных оценок полоски нет.`) });
    }
  });
  for (const e of stored.slice(-1)) {
    const t = e.text, i = place(t);
    out.push({ k: "note", s: "Запись", t: "Claude записал факт", pic: el => el.innerHTML = noteHtml(t, "", `место ${i + 1} из ${L.st?.places?.length}`), x: T(stored.length > 1 ? `Из твоих слов получилось записей: ${stored.length}. Здесь последняя, она легла на свободное место.` : "Из твоих слов получилась одна короткая запись. Она легла на свободное место.", `Мест всего ${L.st?.places?.length}. Каждое место связано со своей группой клеток гиппокампа, которая будет повторять этот факт во сне.`, `Хранится по-английски: <code>${esc(t)}</code>. Место ${i} в <code>state.json</code>, текст в <code>memory.db</code>.`) });
    out.push({ k: "fcells", s: "Клетки", t: "Факт получил свой набор клеток", pic: el => { const c = L.look[t]?.cells; el.innerHTML = c ? lens("s", "Всего 12 005 клеток, включена 3 601. Красная рамка показывает увеличенный кусочек.") : `<span class="wait">Считаю клетки</span>`; if (c) sheet("s", bits(c), null, 1); }, x: T("Кора работает с клетками, а не со словами. Вот так выглядит твой факт для неё. Сам текст лежит отдельно, в записях.", "Похожая фраза включит много этих же клеток. По ним память узнаёт факт, даже если спросить другими словами.", "Клетки EC LII. Текст → <code>all-MiniLM-L6-v2</code> → случайная матрица (сид 202) → 30% самых сильных входов.") });
    out.push({ k: "wait", s: "Ждёт сна", t: "Пока это только запись", pic: el => { el.innerHTML = NET(); const pl = L.st.places.map(p => p.text || p.trace).filter(Boolean); net(el.firstChild, pl.map(name), pl.indexOf(t), () => 1.2); }, x: T("Кора этот факт ещё не учила. Она научится отвечать на его клетки во сне.", "Сейчас Claude знает факт, потому что видит переписку. Если начать новый разговор без сна, он его не вспомнит.", "Место отвечает, только если номер факта совпадает с тем, что учила последняя ночь (<code>brain.slept</code>).") });
  }
  for (const e of forgot.slice(-1)) {
    const t = e.text, tr = L.st?.places?.some(p => p.trace === t);
    out.push({ k: "strike", s: "Вычеркнут", t: "Запись вычеркнута", pic: el => el.innerHTML = noteHtml(t, "out"), x: T("Факт убран из записей. Этот факт память больше не назовёт. Но на вопрос о нём она может по ошибке назвать другой.", `Место освободилось, на него можно записать новый факт. ${me.key === "drop" ? "Чат начат заново: в старой переписке Claude видел бы этот факт." : "Но в этом чате Claude ещё видит факт в переписке. «Новый чат» её убирает."}`, "<code>forget(id)</code>: место = <code>null</code>, строка удалена из <code>memory.db</code>. Веса не меняются.") });
    out.push({ k: "trace", s: tr ? "След" : "Без следа", t: tr ? "А след в связях остался" : "След появиться не успел", pic: el => { if (!tr) return el.innerHTML = noteHtml(t, "out", "в связях ничего нет"); el.innerHTML = NET(); const pl = L.st.places.map(p => p.text || p.trace).filter(Boolean); net(el.firstChild, pl.map(name), pl.indexOf(t), j => j === pl.indexOf(t) ? 3.5 : 1.2, { col: "#8d97a8" }); }, x: tr ? T("Команда «Забыть» не трогает связи. Кора всё ещё может узнать эти клетки, просто бот её ответ больше не использует.", "В опыте с двумя ночами средний вес связей такого факта почти не изменился. Но другие факты стали чаще побеждать в сравнении: 67% верных ответов вместо 83%.", "Тест §119, 8 сидов, 12% модели, объяснение в §149. Можно ли вернуть такой факт, не проверяли. Текст факта остаётся в файлах ночей до «Стереть всё».") : T("Этот факт ещё не спал, поэтому кора ничего о нём не знает.") });
  }
  if (ans && !stored.length && me.key !== "drop") { const got = tries.some(a => a.hits?.texts.length), bad = S.some(e => e.step === "failed"); out.push({ k: "ans", s: "Ответ", t: "Claude отвечает", pic: el => { const p = ans.text.trim().split(/\n\s*\n/)[0]; el.innerHTML = `<div class="say bot">${mdown(p)}</div>` + (p.length < ans.text.trim().length ? `<span class="more">Это начало, весь ответ в чате</span>` : ""); }, x: T(got ? "Память вернула Claude один или несколько фактов. Подходят ли они к вопросу, он решил сам." : bad ? "Память не сработала из-за ошибки программы. Claude ответил без неё." : tries.length ? "Поиск не вернул ни одного факта. Claude ответил без подсказки от памяти." : L.st?.places?.every(p => p.id) ? "Claude ответил, не спрашивая память. Все места в ней заняты: чтобы записать новый факт, забудь один из старых." : "Claude ответил сразу, память для этого не понадобилась.", tries.length ? `Он видит только факты, которые прошли порог, и не больше ${tries.at(-1).scores?.k ?? 3} лучших.` : "", ans.secs ? `Весь ход занял ${num(ans.secs)} с.` : "") }); }
  return out;
}
/* какой факт стоял на месте i в тот момент: потом его могли забыть, а место занять другим */
const taught = (e, i) => e?.who ? e.who[i] : L.st.places[i]?.trace || L.st.places[i]?.text;
function sleepStory(S, n) {
  const awake = S.find(e => e.key === "awake"), fail = S.find(e => e.key === "sleep_error"), started = awake || n?.on && (n.d > 0 || n.stage === "Ночь началась"), P = L.st.places || [], o = n?.order || [], out = [];
  if (fail) return [{ k: "fail", s: "Сбой", t: "Поспать не получилось", pic: el => el.innerHTML = `<div class="say bot">Нет связи с компьютером, на котором идёт сон</div>`, x: T("Компьютер, на котором идёт сон, не ответил. Старая память цела. Попробуй позже.", "", esc(fail.args?.err || "")) }];
  out.push({ k: "bed", s: "Запуск", t: "Модель готовится ко сну", pic: el => el.innerHTML = parts() + `<div class="${started ? "" : "wait"}">${esc(started ? "Модель построена" : n?.on ? n.stage : "Готовимся ко сну")}</div>`, x: T("На мощном компьютере строится модель кусочка мозга: почти 273 тысячи нервных клеток. Это занимает около двух минут. На картинке, сколько основных клеток в каждой части.", "По размеру это 12% гиппокампа крысы и участки коры рядом с ним.", "NEST GPU, <code>--scale 12 --dg-scale 12</code>: DG 143 990, CA1 55 195, CA3 39 585, EC LII 12&nbsp;005, EC LV 7&nbsp;203 клетки и тормозные нейроны.") });
  if (started) out.push({ k: "dream", s: "Повторяет", t: "Гиппокамп повторяет факты", pic: el => {
    const d = awake ? o.length : n.d, cur = d < o.length ? o[d] : -1, txt = i => taught(n, i) || "", c = L.look[txt(cur)]?.cells;
    el.innerHTML = `<div class="scene"><div><b>Гиппокамп</b><small>${cur < 0 ? "закончил повторять" : "включает клетки факта"}</small></div>${cur < 0 ? `<div class="wire"></div>` : `<div class="wire on"><canvas></canvas></div>`}<div><b>Кора</b><small>${cur < 0 && !awake ? "проверяет себя" : awake ? "выучила" : "запоминает"}</small></div></div>
<div class="reps">${[...new Set(o)].sort((a, b) => a - b).map(p => { let k = 0; return `<div class="${p === cur ? "now" : ""}"><span>${esc(name(txt(p)))}</span><span>${o.map((q, i) => q !== p ? "" : `<i class="${i < d ? "d" : i === d ? "n" : ""}"></i>`).join("")}</span><small>${o.filter((q, i) => q === p && i < d).length} из ${o.filter(q => q === p).length}</small></div>`; }).join("")}</div>${cur < 0 && !awake ? `<div class="wait">${esc(n.stage)}</div>` : ""}`;
    const cv = el.querySelector("canvas"); if (cv) mini(cv, c && bits(c)); },
    x: T("Гиппокамп, маленький отдел мозга, снова и снова включает клетки каждого факта. Кора в это время учится на них отвечать. Одна точка означает один повтор.", `${L.st.cfg?.mode === "importance" ? "В среднем факт" : "Каждый факт"} повторяется ${L.st.rounds} раз${many(L.st.rounds, "", "а", "")}, вперемешку с другими.${L.st.cfg?.mode === "importance" ? " Важные факты повторяются чаще, неважные реже." : ""} Один повтор длится полсекунды в мире модели, а компьютер считает его около 5 секунд.`, "Вспышка CA3 → CA1 → EC LII и EC LV, аналог sharp-wave ripple. Связь CA1 → EC LII во сне усилена в 1,3 раза.") });
  if (awake) {
    const k = (L.heat?.link || []).map((v, i) => [v, taught(L.heat, i)]).filter(x => x[0] && x[1]);
    out.push({ k: "links", s: "Выучил", t: "Что стало со связями", pic: el => el.innerHTML = `<div class="race">${k.map(([v, t]) => `<div><span>${esc(name(t))}</span><span style="display:flex;align-items:center;gap:12px"><i style="height:20px;border-radius:0 4px 4px 0;background:${BLUE};width:${Math.max(1, (v - 1) * 400)}%;max-width:80%"></i><b>${v >= 1 ? "+" : "−"}${num((Math.abs(v - 1) * 100).toFixed(1))}%</b></span></div>`).join("")}</div>`, x: T("Полоски показывают, насколько связи каждого факта крепче или слабее, чем до самого первого сна. Теперь можно спрашивать: переписку Claude больше не видит, вся надежда на память.", "Если обе клетки сработали сильнее обычного или обе слабее, связь между ними крепнет. Если одна сильнее обычного, а другая слабее, связь слабеет. После второй ночи свои связи факта могут стать слабее, но чужие слабеют ещё больше, и факт узнаётся лучше. Одна связь меняется совсем немного. Но связей больше миллиона, и вместе они решают, кто отзовётся на вопрос.", "Средний вес связей от клеток факта к его группе EC LV, до сна 1. Правило: Δw = 0.1 · Δx · Δy. Δx считают в два шага: d = x − скользящее среднее этой клетки, затем Δx = d − среднее d по всем клеткам. Δy так же.") });
  }
  return out;
}
let idx = 0, held = false, shown = "", timer, turn = 0;
function show(force) {
  const s = story(), g = (idx = Math.min(idx, Math.max(0, s.length - 1)), s[idx]);
  $("dots").innerHTML = s.map((x, i) => `<li class="${i <= idx ? "was" : ""}"><button data-i="${i}" ${i === idx ? 'aria-current="step"' : ""} aria-label="${esc(x.s)}">${i + 1}</button><span>${esc(x.s)}</span></li>`).join("");
  $("nav").hidden = !s.length; $("prev").disabled = !idx; $("next").disabled = idx >= s.length - 1;
  const key = g ? turn + g.k + JSON.stringify([g.t, g.x]) : "idle"; if (!force && key === shown) return; shown = key;
  const p = $("pic");
  if (!g) { $("ttl").textContent = "Как это устроено, коротко"; p.innerHTML = START; $("txt").innerHTML = T(L.st?.ready ? "Напиши что-нибудь, и здесь по шагам появится, что память сделала с твоим сообщением." : "Выбери в чате готовую память или начни с пустой."); return; }
  $("ttl").textContent = g.t; g.pic(p); $("txt").innerHTML = g.x;
}
function tick() { clearTimeout(timer); const s = story(); timer = setTimeout(() => { if (!held && idx < story().length - 1) { idx++; show(); } tick(); }, s[idx]?.k.startsWith("race") ? 5000 : s[idx]?.k.startsWith("cells") || s[idx]?.k === "fcells" ? 4500 : 2600); }
const go = i => { held = true; idx = i; show(1); };
$("dots").onclick = e => { const b = e.target.closest("button"); if (b) go(+b.dataset.i); };
$("prev").onclick = () => go(idx - 1); $("next").onclick = () => go(idx + 1); $("again").onclick = () => { held = false; idx = 0; show(1); tick(); };

/* ---------- чат ---------- */
const post = (n, b = {}) => fetch("/api/" + n, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }).catch(offline);
const nm = t => `«${esc(name(t))}»`;
const BOT = {
  stored: a => `Новая запись: ${nm(a.text)}. Ждёт сна.`, sleep_start: a => `Ложусь спать. Повторю ${a.k} ${many(a.k, "факт", "факта", "фактов")}, ${L.st?.cfg?.mode === "importance" ? "важные чаще, в среднем" : "каждый"} по ${a.r} раз. Это примерно ${a.m} мин. Рядом видно, какой факт повторяется сейчас.`,
  awake: a => `Готово, проспал ${a.m} мин и всё повторил. Спроси меня о том, что рассказывал.`, asleep: a => `Я сплю, готово ${a.p}%. Отвечу, когда проснусь.`, sleep_few: a => `Чтобы поспать, мне нужно хотя бы 2 факта. Сейчас: ${a.k}.`, sleep_already: () => "Я уже сплю.",
  sleep_error: () => "Поспать не получилось: компьютер для сна не отвечает. Попробуй позже.", error: a => `Что-то сломалось: ${esc(a.err)}`, new: () => "Новый чат. Переписку я забыл, а память осталась.", need_setup: () => "Сначала выбери, с какой памяти начать.",
  dropped: a => `Вычеркнул: ${nm(a.text)}. Начинаем новый чат, чтобы я не вспомнил это из переписки.`, ready: () => `Память пустая. Расскажи мне что-нибудь о себе.`, demo: () => "Я уже выучил 10 фактов об одном человеке. Представь, что это ты, и спрашивай." };
const factList = drop => {
  const F = L.st.places.filter(p => p.id), part = (t, a) => a.length ? `<b>${t}</b><ul>${a.map(p => `<li><span>${esc(name(p.text))}</span>${drop ? `<button data-drop="${p.id}">Забыть</button>` : ""}</li>`).join("")}</ul>` : "";
  return [part("Выучено во сне", F.filter(p => p.slept)), part("Записано, ждёт сна", F.filter(p => !p.slept))].filter(Boolean).join("\n"); };
const LOCAL = {
  facts: () => factList() || "Пока ничего. Расскажи мне что-нибудь.", forget: () => factList(1) || "Забывать пока нечего.",
  help: () => "Можно просто писать словами. Ещё есть команды:\n/facts что я помню\n/sleep поспать и выучить\n/forget забыть факт\n/new новый разговор\n/reset стереть всё" };
/* подсказки открыты, пока чат пуст; потом только по кнопке, чтобы не закрывать переписку */
let open = null;
function hints() { const on = open ?? !L.msgs.length; $("try").hidden = !L.st?.ready || !on; $("hints").setAttribute("aria-expanded", on); $("hints").textContent = on ? "Скрыть подсказки" : "Подсказки"; }
$("hints").onclick = () => { open = $("try").hidden; hints(); chat(); };
function chat() {
  hints();
  const c = $("msgs"), s = L.st;
  const F = s?.places?.filter(p => p.id).length; c.innerHTML = (!L.msgs.length && s?.ready ? `<div class="b">${F ? `Привет! У меня ${F} ${many(F, "факт", "факта", "фактов")}. Спроси о них или расскажи новое.` : BOT.ready()}</div>` : "") + L.msgs.map(m => `<div class="b ${m.who === "me" ? "me" : m.key === "stored" ? "log" : ""}">${m.text === "/sleep" ? "Поспи и выучи" : m.local ? LOCAL[m.local]() : m.key === "drop" ? `Забудь: ${nm(m.args.text)}` : BOT[m.key] ? BOT[m.key](m.args || {}) : m.html ?? mdown(m.text)}</div>`).join("") + (s?.busy && s.night == null ? `<div class="b"><span class="wait">${s.public ? "Думаю. Ответ занимает от одной до трёх минут" + (s.queue ? `, в очереди ещё ${s.queue}` : "") : "Думаю"}</span></div>` : ""); const z = c.lastElementChild; c.scrollTop = z ? Math.min(c.scrollHeight, z.offsetTop - c.offsetTop - 70) : 0;
}
const local = (k, t) => { L.msgs.push({ who: "me", text: t }, { who: "bot", local: k }); chat(); };
const cmd = { "/facts": () => local("facts", "Что ты помнишь?"), "/forget": () => local("forget", "Хочу, чтобы ты забыл факт"), "/help": () => local("help", "Что ты умеешь?"), "/start": () => local("help", "Что ты умеешь?"), "/sleep": () => post("sleep"), "/new": () => post("new"), "/reset": () => wipe() };
$("say").onsubmit = e => { e.preventDefault(); const t = $("inp").value.trim(); if (!t) return; $("inp").value = ""; t[0] === "/" ? (cmd[t.toLowerCase()] || cmd["/help"])() : post("say", { texts: [t] }); };
$("cfacts").onclick = cmd["/facts"]; $("cforget").onclick = cmd["/forget"]; $("sleep").onclick = cmd["/sleep"]; $("cnew").onclick = cmd["/new"]; $("creset").onclick = () => wipe();
let sure; function wipe() { const b = $("creset"); if (sure) { clearTimeout(sure); sure = null; b.textContent = "Стереть всё"; return post("reset"); } b.textContent = "Точно?"; b.focus(); sure = setTimeout(() => { sure = null; b.textContent = "Стереть всё"; }, 5000); }
document.addEventListener("click", e => { const b = e.target.closest("[data-drop]"); if (b) { b.disabled = true; post("forget", { id: b.dataset.drop }); } });
let size = 6; pick("size", [[6, "6 фактов"], [10, "10"], [12, "12"]], 6, v => size = +v); $("make").onclick = () => post("setup", { size, mode: $("imp").checked ? "importance" : "equal" }); $("demo").onclick = () => post("demo");
const TELL = ["Весной я переехал в Лиссабон.", "У меня аллергия на пенициллин.", "Мой пёс Бруно ест только корм со вкусом лосося.", "По четвергам вечером я учусь играть на виолончели.", "Моя сестра Клара выходит замуж 14 июня.", "На работу я езжу на красной «Веспе».", "Моей бабушке Розе в августе исполнится девяносто.", "Терпеть не могу кинзу в любой еде.", "Я болею за «Бенфику» и смотрю каждый матч.", "Осенью я готовлюсь пробежать первый полумарафон."];
const qs = k => D.presets.filter(p => p.kind === k), IDEAS = { tell: TELL, direct: qs("direct").map(p => p.q), one: [...qs("one"), ...qs("two")].map(p => p.q), none: qs("none").map(p => p.q) }, KN = { tell: "Расскажи", direct: "Спроси", one: "Намекни", none: "Проверь" };
let kind = "tell", off = 0;
function ideas() {
  const own = (L.st?.places || []).filter(p => p.id && !demo(p.text)).map(p => L.look[p.text]).filter(x => x?.q), some = L.st?.places?.some(p => p.id && demo(p.text));
  const a = { direct: [...own.map(x => x.q), ...(some ? IDEAS.direct : [])], one: [...own.map(x => x.hint), ...(some ? IDEAS.one : [])] }[kind] || IDEAS[kind];
  if (!a.length) return $("ideas").innerHTML = `<p style="margin:8px 4px;color:var(--mute)">Сначала расскажи что-нибудь о себе, и здесь появятся вопросы о твоих фактах.</p>`;
  const s = [...new Set([0, 1, 2].map(i => a[(off + i) % a.length]))], no = !L.st?.ready || L.st.busy || L.st.night != null; $("ideas").innerHTML = s.map(t => `<button data-t="${esc(t)}" ${no ? "disabled" : ""}>${esc(t)}</button>`).join("") + `<button data-more style="border:0;color:${BLUE};text-align:center">${kind === "tell" ? "Другие примеры" : kind === "one" ? "Другие намёки" : kind === "none" ? "Другие вопросы о том, чего не говорили" : "Другие вопросы"}</button>`; }
const kinds = () => pick("kind", Object.entries(KN), kind, v => { kind = v; off = 0; ideas(); });
$("ideas").onclick = e => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.t) { open = null; post("say", { texts: [b.dataset.t] }); } else { off += 3; ideas(); } };

/* ---------- полка с фактами ---------- */
let fil = "all"; pick("ffil", [["all", "Все"], ["ok", "Выученные"], ["new", "Ждут сна"], ["ghost", "Забытые"]], fil, v => { fil = v; shelf(); });
function shelf() {
  const P = L.st?.places || [], C = [];
  for (const p of P) { if (p.id) C.push([p.slept ? "ok" : "new", p.text, p.id]); if (p.trace && p.trace !== p.text) C.push(["ghost", p.trace]); }
  const n = k => C.filter(c => c[0] === k).length; $("fsum").textContent = P.length ? `Выучено: ${n("ok")}. Ждут сна: ${n("new")}. Забыто, но след остался: ${n("ghost")}. Свободных мест: ${P.filter(p => !p.id).length} из ${P.length}.` : "Память ещё не создана.";
  const F = C.filter(c => fil === "all" || c[0] === fil), SUB = { ok: "Выучено во сне", new: "Записано, ждёт сна", ghost: "Забыто, след в связях остался" };
  $("shelf").innerHTML = F.map(([k, t, id]) => `<div class="card ${k}"><small>${SUB[k]}</small><b>${esc(name(t))}</b><canvas data-c="${esc(t)}" role="img" aria-label="Клетки этого факта"></canvas><span class="l3"><code>${esc(t)}</code></span>${id ? `<button data-drop="${id}" ${L.st.busy || L.st.night != null ? "disabled" : ""}>Забыть</button>` : ""}</div>`).join("") + (fil === "all" ? P.filter(p => !p.id && !p.trace).map(() => `<div class="card none">Свободное место</div>`).join("") : F.length ? "" : `<div class="card none">Таких фактов сейчас нет</div>`);
  for (const c of $("shelf").querySelectorAll("canvas")) mini(c, L.look[c.dataset.c]?.cells && bits(L.look[c.dataset.c].cells));
}

/* ---------- главы ---------- */
const PEX = [["Мой пёс ест только лосося", "Чем кормить собаку?"], ["Мой пёс ест только лосося", "На работу я езжу на мотороллере"], ["У меня аллергия на пенициллин", "Мне нельзя некоторые лекарства"]];
$("pex").innerHTML = PEX.map((p, i) => `<button type="button" data-i="${i}">${esc(p[0])} / ${esc(p[1])}</button>`).join("");
$("pex").onclick = e => { const b = e.target.closest("button"); if (b) { [$("pa").value, $("pb").value] = PEX[b.dataset.i]; $("pair").requestSubmit(); } };
$("pair").onsubmit = e => { e.preventDefault(); const a = $("pa").value.trim(), b = $("pb").value.trim(); if (!a || !b) return; if (!L.online) { $("cmpout").innerHTML = "Для своих фраз нужен запущенный сервер."; return; } $("cmpout").innerHTML = `<span class="wait">Считаю клетки</span>`; post("compare", { a, b }); };
function compared(e) {      // результат приходит всем гостям, поэтому рядом стоят сами фразы
  if (e.error) { $("cmpout").textContent = "Не получилось: " + e.error; return; }
  $("cmpout").innerHTML = (e.a ? `<p>«${esc(e.a)}» и «${esc(e.b)}»</p>` : "") + lens("c", "Все клетки: синие включает первая фраза, оранжевые вторая, фиолетовые общие.") + `<div class="cmp">${waffle(e.same, " клеток первой фразы включила и вторая")}${waffle(ON * .3, " совпало бы у случайных фраз")}</div>${e.en ? `<p class="l3">${esc(e.en[0])} / ${esc(e.en[1])}</p>` : ""}`; sheet("c", bits(e.cells[0]), bits(e.cells[1]), 1);
}
function sample() { const c = D.cues.findIndex(c => c.cue.startsWith("Bruno is an animal")); compared({ cells: [D.codes[3], D.cues[c].code], same: D.cues[c].ov[3] }); $("pa").value = "Бруно ест только корм с лососем"; $("pb").value = "Бруно, животное, которому нужна еда"; }
sample();

$("lf").innerHTML = DEMO.map((t, i) => `<option value="${i}">${t}</option>`).join(""); $("lf").value = 5;
function links() { const f = +$("lf").value, r = +$("lr").value, v = D.link[f][r]; $("lrn").textContent = r; $("lrv").textContent = r ? `+${num(((v - 1) * 100).toFixed(1))}%` : "0%"; $("lrt").textContent = r ? "настолько связи этого факта крепче, чем до сна. Это одна ночь готовой памяти. Линии нарисованы толще, чем на самом деле." : "До сна все связи одинаковые. Двигай ползунок."; const o = [0, 1, 2, 3, 4].map(i => (f + i) % 10); net($("net"), o.map(i => DEMO[i]), 0, j => j ? 1.6 : 1.6 + (v - 1) * 50); }
$("lf").onchange = $("lr").oninput = links; links();

let qk = "direct", qi = 2;
function quiz(all) {
  const a = qk === "one" ? [...qs("one"), ...qs("two")] : qs(qk), p = a[qi]; if (all) $("qq").innerHTML = a.map((x, i) => `<button data-i="${i}" aria-pressed="${i === qi}">${esc(x.q)}</button>`).join("");
  const top = c => Math.max(...c.s), c = p.cues.reduce((x, y) => top(y) > top(x) ? y : x); race($("qrace"), c.s.map((v, i) => [DEMO[i], v, "hit"]), .044);
  const w = c.s.map((v, i) => [v, i]).filter(x => x[0] >= .044).map(x => x[1]), ok = p.want.length && p.want.every(i => w.includes(i)), some = p.want.some(i => w.includes(i));
  $("qtxt").textContent = !p.want.length ? w.length ? "Об этом не говорили, а память всё равно назвала факт. Claude должен заметить, что он не подходит." : "Об этом не говорили, и память промолчала. Всё верно." : ok ? "Нужный факт прошёл порог." : some ? "Нужны были два факта, порог прошёл только один." : w.length ? "Порог прошёл не тот факт. Память ошиблась." : `Нужен был факт «${DEMO[p.want[0]]}», но он не дошёл до порога. Память не догадалась.`;
}
pick("qk", [["direct", "Прямой вопрос"], ["one", "Намёк"], ["none", "Чего не говорили"]], qk, v => { qk = v; qi = 0; quiz(1); });
$("qq").onclick = e => { const b = e.target.closest("button"); if (b) { qi = +b.dataset.i; for (const x of $("qq").children) x.setAttribute("aria-pressed", x === b); quiz(); } }; quiz(1);
$("dict").innerHTML = [["Карта клеток", "Вход коры, слой EC LII: 12 005 модельных нейронов"], ["Набор клеток факта", "3 601 активный нейрон, код фразы"], ["Группа коры", "Выход коры, слой EC LV: 7 203 нейрона, группа примерно из 200 на факт"], ["Связи", "1 440 600 синапсов EC LII → EC LV"], ["Гиппокамп", "Зубчатая извилина, CA3 и CA1"], ["Сон", "Полная симуляция на GPU: гиппокамп проигрывает факты, кора учится"], ["Порог", "Минимальная оценка: 0.0227, 0.044 или 0.0385 для памяти на 6, 10 и 12 фактов"], ["Записка", "Подсказка Claude для поиска, вызов recall"]].map(([a, b]) => `<tr><td><b>${a}</b></td><td>${b}</td></tr>`).join("");

/* ---------- уровни и связь с сервером ---------- */
let lvl = 1; try { lvl = +localStorage.lvl || 1; } catch {}
const setLvl = v => { document.body.dataset.l = v; try { localStorage.lvl = v; } catch {} }; pick("lvl", [[1, "Просто"], [2, "Подробнее"], [3, "Как учёному"]], lvl, setLvl); setLvl(lvl);
function state(s) {
  const was = L.st; L.st = s; const no = !s.ready;
  $("setup").hidden = !no; document.querySelectorAll("#pub, .pub").forEach(p => p.hidden = !s.public); for (const i of ["msgs", "say", "cmds"]) $(i).hidden = no;
  $("sleep").classList.toggle("go", s.places?.some(p => p.id && !p.slept)); $("sleep").textContent = s.night != null ? "Память спит" : `Поспать, около ${s.minutes} мин`;
  for (const b of $("cmds").children) b.disabled = s.busy || s.night != null; $("cfacts").disabled = $("hints").disabled = false; $("say").querySelector("button").disabled = s.busy || s.night != null;
  if (s.ready && (!was?.ready || s.nights !== was.nights)) { kind = s.places.some(p => p.slept) ? "direct" : "tell"; off = 0; kinds(); }
  ideas(); chat(); shelf(); show();
}
function on(e) {
  const k = e.kind;
  if (k === "hello") { Object.assign(L, { online: true, msgs: e.msgs, steps: e.steps, look: e.look, night: null, heat: null }); turn++; for (const x of e.last) if (x.kind === "night" || x.kind === "heat") L[x.kind] = x; state(e.state); idx = 99; show(1); return; }
  if (k === "state") return state(e);
  if (k === "look") { Object.assign(L.look[e.text] ??= {}, e); chat(); shelf(); ideas(); return show(1); }
  if (k === "compare") return compared(e);
  if (k === "clear") { Object.assign(L, { msgs: [], steps: [], night: null, heat: null }); turn++; idx = 0; chat(); sample(); return show(1); }
  if (k === "heat") { L.heat = e; return show(1); }
  if (k === "night") { L.night = e; return show(1); }
  if (k === "msg") { L.msgs.push(e); if (e.who === "me") { L.steps = []; turn++; idx = 0; held = false; } }
  if (["msg", "step", "code", "scores"].includes(k)) { L.steps.push(e); if (k === "msg") chat(); show(); }
}
function offline() { L.online = false; $("setup").hidden = false; $("setup").innerHTML = `<h3>Чат сейчас выключен</h3><p>Запусти сервер в папке проекта и открой <code>http://127.0.0.1:8377</code></p><code>.venv/bin/python tg_bot/viz/server.py</code>`; for (const i of ["msgs", "try", "say", "cmds"]) $(i).hidden = true; }
kinds(); ideas(); shelf(); show(1); tick();
if (location.protocol !== "file:") { const s = new EventSource("/events"); s.onmessage = m => on(JSON.parse(m.data)); s.onerror = () => { offline(); s.addEventListener("open", () => location.reload(), { once: true }); }; } else { offline(); $("tech").href = "tech.html"; document.querySelectorAll(".ins").forEach(a => a.href = "inside.html" + a.hash); }
}
