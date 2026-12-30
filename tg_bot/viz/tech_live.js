{ // живой режим: всё, что здесь двигается, пришло событием от server.py
const { $, D, T, esc, pct, css, showTip, pick, N, box, pts, ZONES, RY, CW, BH, stop, draw } = window.V;
const NAME = { ...Object.fromEntries(Object.entries(N).map(([k, n]) => [k, [n[2], n[3], n[4]]])),
  tg: ["Эта страница", "ваш чат", "Здесь вместо Telegram работает страница. Она отправляет реплики серверу и получает каждое событие в момент, когда оно случилось."],
  loop: ["server.py", "сервер сайта", "Принимает реплики и команды страницы и выполняет их по одной."],
  talk: ["say()", "ход разговора", "Один ход: берёт замок памяти, вызывает Claude, сообщает о новых записанных фактах."],
  prog: ["watch()", "лог ночи, раз в секунду", "Читает лог, который приходит с GPU-сервера, и показывает, какой факт проигрывается сейчас."],
  back: ["WebBackend", "места, ночи, оценки", N.back[4]],
  night: ["gpu_night.py", "ночь на GPU-сервере", "Отправляет код и факты на GPU-сервер по ssh, запускает там полную модель и забирает спайки коры."] };
const OFF = { "tg,loop": -1, "loop,tg": 1, "agent,claude": -1, "claude,agent": 1, "back,serv": 1, "serv,back": -1, "db,serv": 1, "serv,db": -1, "back,codes": -1, "codes,back": 1, "back,probe": -1, "probe,back": 1, "back,night": -1, "night,nfile": 0, "nfile,join": -1, "join,learned": 1 };
const REPLAY = [["night", "ca3"], ["ca3", "ca1"], ["ca1", "ecii"], ["ca1", "eclv"]], GROUPS = { 6: 35, 10: 35, 12: 42 };
const L = { st: null, on: {}, turn: [], cur: null, night: null, scores: null, turnScores: [], code: null, heat: null, node: null };
let q = [], busy = false, size = 10, mode = "equal", kind = "tell", hf = 0;
const post = (name, body = {}) => fetch("/api/" + name, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => lost());
const say = texts => post("say", { texts });
const clock = t => new Date(t * 1000).toLocaleTimeString("ru"), secs = t => Math.max(0, Math.round(Date.now() / 1000 - t));
const dur = s => s < 90 ? `${Math.round(s)} с` : `${Math.floor(s / 60)} мин ${Math.round(s % 60)} с`;
const was = (e, i) => e?.who ? e.who[i] || `место ${i}, пусто` : label(i);      // факт, который стоял на месте в тот момент
const label = i => { const p = L.st?.places?.[i]; return p?.text || p?.trace || `место ${i}, пусто`; };

/* ---------- схема ---------- */
function map() {
  const nightOn = L.night?.on && L.on.night && L.night.stage === "Ночь началась" && L.night.d < L.night.e, cur = L.cur;
  let h = `<defs>${[["a", "var(--v)"], ["b", "var(--o)"]].map(([i, c]) => `<marker id="l${i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" fill="${c}"/></marker>`).join("")}</defs>`;
  ZONES.forEach(([t, a, b], i) => { const y = RY[a] - 22, hh = RY[b] + BH + 16 - y; h += `<rect x="4" y="${y}" width="950" height="${hh}" rx="12" fill="var(--pan)"/><text transform="translate(21 ${y + hh / 2}) rotate(-90)" text-anchor="middle" font-size="12" font-weight="600" fill="var(--mute)">${["Чат и API", "Процесс сервера", t, "Файлы", t][i]}</text>`; });
  const path = (a, b, hot) => `<path class="${hot ? "flow" : ""}" d="M${pts(a, b, OFF[a + "," + b] ?? 0).map(p => p.map(v => v.toFixed(1)).join(" ")).join("L")}" fill="none" stroke="var(${hot ? "--o" : "--v"})" stroke-width="${hot ? 3.5 : 2}" stroke-linejoin="round" marker-end="url(#l${hot ? "b" : "a"})"/>`;
  for (const [a, b] of L.turn) if (!cur || cur.a !== a || cur.b !== b) h += path(a, b, false);
  if (nightOn) for (const [a, b] of REPLAY) h += path(a, b, true);
  if (cur) h += path(cur.a, cur.b, true);
  for (const k in N) {
    const b = box(k), [t, u] = NAME[k], hot = cur?.a === k || cur?.b === k || k in L.on || nightOn && ["ca3", "ca1", "ecii", "eclv", "dg", "lock"].includes(k), used = hot || L.turn.some(e => e.includes(k));
    h += `<g class="nd${k in L.on ? " on" : ""}" data-k="${k}" tabindex="0" role="button" aria-label="${esc(t)}: ${esc(u)}"><rect x="${b.x}" y="${b.y}" width="${CW}" height="${BH}" rx="8" fill="${L.node === k ? "var(--soft)" : "var(--bg)"}" stroke="var(${hot ? "--o" : used ? "--v" : "--line"})" stroke-width="${hot ? 3 : 1.5}"/><text x="${b.cx}" y="${b.y + 21}" text-anchor="middle" font-size="14" font-weight="600" fill="var(--ink)">${esc(t)}</text><text x="${b.cx}" y="${b.y + 38}" text-anchor="middle" font-size="12" fill="var(--mute)"${k in L.on ? ` data-since="${L.on[k].t}"` : ""}>${esc(k in L.on ? "работает " + secs(L.on[k].t) + " с" : u)}</text></g>`;
  }
  $("lmap").setAttribute("viewBox", "0 0 958 688"); $("lmap").innerHTML = h;
}
function now() {
  if (L.node) { const n = NAME[L.node]; $("lnow").innerHTML = `<p><b>${esc(n[0])}.</b> ${esc(n[2])}</p>`; return; }
  const c = L.cur, on = Object.values(L.on).at(-1);
  $("lnow").innerHTML = c ? `<p><b>${esc(NAME[c.a][0])} → ${esc(NAME[c.b][0])}.</b> ${esc(c.text)}</p>${c.data ? `<code>${esc(c.data)}</code>` : ""}`
    : on ? `<p><b>${esc(on.text)}</b><span class="wait"></span></p>${on.node === "night" && L.night?.on ? `<p>${esc(L.night.stage)}${L.night.stage === "Ночь началась" && L.night.d < L.night.e ? `. Сейчас проигрывается: ${esc(was(L.night, L.night.order[L.night.d]))}` : ""}</p>` : ""}` : `<p class="s">Сейчас ничего не работает. Напишите боту, и здесь появится каждый шаг. Нажмите на блок, чтобы прочитать, что он делает.</p>`;
}
$("lmap").onclick = e => { const g = e.target.closest(".nd"); L.node = g && L.node !== g.dataset.k ? g.dataset.k : null; map(); now(); };
$("lmap").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); const k = e.target.dataset?.k; $("lmap").onclick(e); k && $("lmap").querySelector(`[data-k=${k}]`).focus({ preventScroll: true }); } };

/* ---------- чат ---------- */
const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/^[-*] /gm, "• ");
function bubble(m) {
  const d = document.createElement("div"), c = $("lchat"); d.className = "bub" + (m.who === "me" ? " me" : "");
  d.innerHTML = (m.html ?? md(m.text)) + (m.secs ? `<div class="s" style="margin-top:4px;font-size:12px">${clock(m.t)}, ответ за ${m.secs} с</div>` : "");
  c.append(d); typing();
}
function typing() {
  const c = $("lchat"); c.querySelector(".typ")?.remove();
  const s = L.st, on = L.on.probe ? "Кора вспоминает" : L.on.codes ? "Подсказка превращается в код" : L.on.claude ? "Claude думает" : s?.busy && s.night == null ? "Работаю" : "";
  if (on) { const d = document.createElement("div"); d.className = "bub typ"; d.innerHTML = `<span class="wait">${on}</span>`; c.append(d); }
  c.scrollTop = c.scrollHeight;
}
$("lsay").onsubmit = e => {
  e.preventDefault(); const t = $("ltext").value.trim(); if (!t) return; $("ltext").value = "";
  const cmd = { "/sleep": "sleep", "/new": "new" }[t.toLowerCase()];
  if (cmd) post(cmd); else if (t.toLowerCase() === "/reset") askReset();
  else if (t[0] === "/") bubble({ who: "bot", text: "На сайте работают /sleep, /new и /reset. Список фактов и состояние памяти видны под чатом.", t: Date.now() / 1000 });
  else say([t]);
};
$("ltext").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("lsay").requestSubmit(); } };
$("lsleep").onclick = () => post("sleep"); $("lnew").onclick = () => post("new");
let armed;
function askReset() { const b = $("lreset"); b.textContent = "Точно стереть?"; b.classList.add("go"); b.focus(); clearTimeout(armed); armed = setTimeout(() => { armed = null; b.textContent = "Стереть всё"; b.classList.remove("go"); }, 5000); }
$("lreset").onclick = () => { if (!armed) return askReset(); clearTimeout(armed); armed = null; $("lreset").textContent = "Стереть всё"; $("lreset").classList.remove("go"); post("reset"); };
$("lmake").onclick = () => post("setup", { size, mode }); $("ldemo").onclick = () => post("demo");
pick("lsize", [[6, "6 фактов"], [10, "10 фактов"], [12, "12 фактов"]], size, v => size = +v);
pick("lmode", [["equal", "Поровну"], ["importance", "По важности"]], mode, v => mode = v);

/* ---------- готовые реплики ---------- */
const TELL = ["Весной я переехал в Лиссабон.", "Моя сестра Клара выходит замуж 14 июня.", "У меня аллергия на пенициллин.", "Мой пёс Бруно ест только корм со вкусом лосося.", "По четвергам вечером я учусь играть на виолончели.", "Я болею за «Бенфику» и смотрю каждый матч.", "На работу я езжу на красной «Веспе».", "Моей бабушке Розе в августе исполнится девяносто.", "Осенью я готовлюсь пробежать первый полумарафон.", "Терпеть не могу кинзу в любой еде."];
const FORGET = ["Забудь, пожалуйста, что у меня аллергия на пенициллин.", "Забудь всё про свадьбу Клары.", "Удали из памяти, чем кормить Бруно.", "Забудь, что я не люблю кинзу."];
const K = { tell: ["Рассказать факт", "Claude запишет факт на свободное место. Вспомнить его после нового разговора можно только после сна."], direct: ["Спросить прямо", "Вопрос о записанном факте другими словами."], one: ["Косвенная связь", "Факт не назван, его надо угадать по ситуации: аптека ведёт к аллергии. Такие связи память находит редко, смотрите на оценки ниже."], two: ["Связь двух фактов", "Для ответа нужны сразу два факта. Это самый трудный вид вопросов."], none: ["Не говорили", "Верный ответ: «не помню»."], forget: ["Забыть", "Claude сначала ищет факт через кору, потом удаляет запись. След в коре остаётся."] };
const lines = () => kind === "tell" ? TELL : kind === "forget" ? FORGET : D.presets.filter(p => p.kind === kind).map(p => p.q);
function presets() {
  $("lkd").textContent = K[kind][1];
  $("lq").innerHTML = (kind === "tell" ? `<button class="go" data-all="3">Рассказать первые 3</button><button class="go" data-all="10">Рассказать все 10</button>` : "") + lines().map((t, i) => `<button data-i="${i}">${esc(t)}</button>`).join("");
  lockAll();
}
const kinds = () => pick("lk", Object.entries(K).map(([k, v]) => [k, v[0]]), kind, v => { kind = v; presets(); });
$("lq").onclick = e => { const b = e.target.closest("button"); if (b) say(b.dataset.all ? TELL.slice(0, Math.min(+b.dataset.all, L.st.places.filter(p => !p.id).length || 1)) : [lines()[b.dataset.i]]); };
function lockAll() { const s = L.st, no = !s?.ready || s.busy || s.night != null; for (const b of [...$("lq").children, $("lnew"), $("lreset"), $("lsleep"), $("ldemo"), $("lmake"), ...$("lplaces").querySelectorAll("button")]) b.disabled = b.id === "ldemo" ? s?.busy || !s?.demo : b.id === "lmake" ? s?.busy : no; $("lsay").querySelector("button").disabled = !s?.ready || s.busy; }

/* ---------- состояние ---------- */
function state(s) {
  const first = !L.st, slept = s.nights > (L.st?.nights ?? s.nights); L.st = s;
  $("lset").hidden = s.ready; $("lsay").hidden = $("lacts").hidden = $("lpre").hidden = !s.ready;
  const P = s.places || [], n = P.filter(p => p.id).length, k = P.filter(p => p.slept).length;
  $("lsub").textContent = !s.ready ? "память не создана" : s.night != null ? "спит" : `${n} из ${P.length} мест занято, выучено ${k}`;
  $("lsleep").textContent = s.ready ? `Отправить на сон, около ${s.minutes} мин` : "Отправить на сон";
  $("lpsum").textContent = s.ready ? `Ночей: ${s.nights}. Повторов на факт за ночь: ${s.rounds}${s.cfg.mode === "importance" ? " в среднем, важным больше" : ""}. Порог ответа: ${s.thr}. Режим: ${T["mode_name_" + s.cfg.mode]}.` : "Создайте память или загрузите демо.";
  $("lplaces").tBodies[0].innerHTML = P.map((p, i) => "<tr>" + [i, p.id ? esc(p.text) + (s.cfg.mode === "importance" ? ` <span class="s">важность ${p.imp.toFixed(2)}</span>` : "") : '<span class="s">пусто</span>',
    p.slept ? '<span class="yes">да</span>' : p.id ? '<span class="no">нет, ждёт сна</span>' : '<span class="no">нет, место пустое</span>',
    !p.trace ? "нет" : p.slept ? "этот факт" : `<span class="no">остался:</span> ${esc(p.trace)}`, p.id ? `<button data-id="${p.id}">Забыть</button>` : ""].map((c, j) => `<td data-l="${["Место", "Факт", "Ответит?", "След в коре", ""][j]}">${c}</td>`).join("") + "</tr>").join("");
  if (first || slept) { kind = k ? "direct" : "tell"; kinds(); presets(); }
  lockAll(); stat(); typing(); flags();
}
$("lplaces").onclick = e => { const b = e.target.closest("button"); if (b) post("forget", { id: b.dataset.id }); };
function stat() {
  const s = L.st, n = L.night;
  $("lstat").innerHTML = !s ? "" : s.night != null ? `<b>Память спит.</b> ${esc(n?.on ? n.stage : "Ночь начинается")}${n?.on && n.d ? `, событие ${n.d} из ${n.e}` : ""}.` : s.ready ? `<b>Живая память.</b> Отвечает настоящий Claude, ночь идёт на GPU-сервере, вопрос к коре считает процессор этого сервера.` : "<b>Начните здесь:</b> загрузите демо-память и сразу спрашивайте или создайте пустую.";
}

/* ---------- ответ коры и код ---------- */
function scores() {
  const e = L.scores; $("lans").hidden = !e; if (!e) return; $("lcue").textContent = `Подсказка Claude: ${e.cue}`;
  const Z = 25, max = Math.max(.1, ...e.s.map(v => Math.abs(v ?? 0))), sc = v => v / max * 72;
  $("lbars").innerHTML = e.s.map((v, i) => v == null ? "" : `<div><span>${esc(was(e, i))}</span><span class="tr" data-tip="${e.open[i] ? e.back.includes(i) ? "Факт вернулся к Claude" : v >= e.thr ? `Выше порога, но не среди ${e.k} лучших: к Claude не ушёл` : "Ниже порога: память молчит" : "Место закрыто: факт забыт или ждёт сна"}">${v >= 0 ? `<i style="left:${Z}%;width:${sc(v)}%;background:var(${!e.open[i] ? "--mute" : e.back.includes(i) ? "--o" : "--v"})"></i>` : `<i class="neg" style="left:${Z - Math.min(Z, sc(-v))}%;width:${Math.min(Z, sc(-v))}%"></i>`}<u style="left:${Z + sc(e.thr)}%"></u></span><b>${v.toFixed(3)}</b></div>`).join("") + `<p class="s" style="margin-top:10px">Черта показывает порог ${e.thr}. <span style="color:var(--o)">■</span> вернулось к Claude (не больше ${e.k} лучших), <span style="color:var(--v)">■</span> не вернулось, <span style="color:var(--mute)">■</span> место закрыто: факт забыт или ждёт сна.</p>`;
}
const cells = b => { const s = atob(b), o = new Uint8Array(12005); for (let i = 0; i < 12005; i++) o[i] = s.charCodeAt(i >> 3) >> (7 - (i & 7)) & 1; return o; };
function code(fresh) {
  const e = L.code, cv = $("lcode"), g = cv.getContext("2d"), sel = $("lcf"); g.clearRect(0, 0, 155, 78);
  if (!e) return;
  if (fresh) { sel.innerHTML = e.overlap.map((v, i) => v == null ? "" : `<option value="${i}">${v} общих клеток: ${esc(was(e, i))}</option>`).join(""); sel.value = e.overlap.indexOf(Math.max(...e.overlap)); }
  const A = cells(e.cells), F = e.facts[+sel.value] ? cells(e.facts[+sel.value]) : new Uint8Array(12005), col = ["--v", "--t", "--o", "--soft"].map(v => css(cv.parentNode, v)); let n = 0;
  for (let i = 0; i < 12005; i++) { const s = F[i] + 2 * A[i]; if (s === 3) n++; g.fillStyle = col[s ? s - 1 : 3]; g.fillRect(i % 155, i / 155 | 0, 1, 1); }
  $("lcodecap").innerHTML = `<span style="color:var(--v)">■</span> только факт&ensp;<span style="color:var(--t)">■</span> только вопрос&ensp;<span style="color:var(--o)">■</span> обе: ${n} из 3601, это ${pct(n / 3601)}. Случайно совпало бы около 30%.`;
}
$("lcf").onchange = () => code();

/* ---------- ночь ---------- */
$("lbrain").innerHTML = $("brain").innerHTML;
function night() {
  const n = L.night, s = L.st; $("lnight").hidden = !s?.ready || !n?.on && !L.heat; if ($("lnight").hidden) return;
  const live = n?.on, at = live ? $("lpre") : $("llog").previousElementSibling;   // во время ночи панель стоит сразу под схемой
  if (at.previousElementSibling !== $("lnight")) at.before($("lnight"));
  const o = n?.order || [], G = GROUPS[s.cfg.size], run = n?.on && n.d < n.e && n.stage === "Ночь началась", i = run ? o[n.d] : null;
  $("lnh").textContent = live ? "Ночь идёт" : L.heat ? `Последняя ночь: номер ${L.heat.night}` : "Ночь";
  const el = live && n.started ? secs(n.started) : 0;
  $("lnp").innerHTML = live ? `${esc(n.stage)}${n.stage === "Ночь началась" ? `, прошло событий: <b>${n.d} из ${n.e}</b>` : ""}. Идёт уже <b id="lel" data-since="${n.started || ""}">${dur(el)}</b>.` : L.heat ? `Веса EC LII → EC LV ушли от начальных в среднем на <b>${L.heat.dev}</b>.` : esc(n?.stage || "");
  $("lbrain").querySelectorAll("path[class]").forEach(p => p.setAttribute("class", run ? "flow" : "still"));
  $("lhfig").hidden = !L.heat;
  $("lcap").textContent = i == null ? `${G} групп CA3. Во сне здесь загораются группы проигрываемого факта.` : `Проигрывается место ${i}: «${was(n, i).replace(/\.$/, "")}». Его группы CA3 загораются слева направо.`;
  $("lca3").innerHTML = Array.from({ length: G }, (_, g) => { const own = i != null && g % s.cfg.size === i; return `<i class="${own ? "hit" : ""}" style="animation-delay:${Math.floor(g / s.cfg.size) * .3}s" data-tip="Группа CA3 ${g}, место ${g % s.cfg.size}"></i>`; }).join("");
  $("lsh").hidden = !o.length; $("lsched").innerHTML = o.length ? [...new Set(o)].sort((a, b) => a - b).map(p => `<div><span>${esc(was(n, p))}</span><span class="ev">${o.map((x, t) => x === p ? `<i class="${!live || t < n.d ? "" : run && t === n.d ? "cur" : "fut"}" style="left:${t / o.length * 100}%;width:max(2px,${85 / o.length}%)"></i>` : "").join("")}</span><b>${o.filter(x => x === p).length}</b></div>`).join("") : "";
}
function heat(fresh) {
  const e = L.heat, c = $("lheat"), g = c.getContext("2d"), sel = $("lhf"); c.width = 640; c.height = 700; g.fillStyle = "#26104a"; g.fillRect(0, 0, 640, 700);
  if (!e) { sel.innerHTML = ""; return; }
  if (fresh) { sel.innerHTML = e.events.map((n, i) => n ? `<option value="${i}">${esc(was(e, i))}</option>` : "").join(""); hf = e.events[hf] ? hf : e.events.findIndex(n => n); sel.value = hf; e.raw = atob(e.heat); }
  const h = 700 / e.groups;
  for (let r = 0; r < e.groups; r++) for (let b = 0; b < 32; b++) { const v = Math.sqrt(hv(hf, r, b)); g.fillStyle = `rgb(${38 + 217 * v},${16 + 224 * v},${74 + 176 * v})`; g.fillRect(b * 20, r * h, 20, h - 1); }
  g.strokeStyle = "#ff8a55"; g.lineWidth = 5; g.strokeRect(120, 3, 80, 694);
  $("lhcap").textContent = `Ночь ${e.night}, ${e.groups} групп EC LV, среднее по событиям этого факта: ${e.events[hf]}. Строка показывает группу, чем светлее, тем больше спайков.`;
}
const hv = (p, r, b) => L.heat.raw.charCodeAt((p * L.heat.groups + r) * 32 + b) / 255;
$("lhf").onchange = e => { hf = +e.target.value; heat(); };
$("lheat").onpointermove = e => { if (!L.heat) return; e.stopPropagation(); const b = $("lheat").getBoundingClientRect(), x = Math.min(31, (e.clientX - b.left) / b.width * 32 | 0), r = Math.min(L.heat.groups - 1, (e.clientY - b.top) / b.height * L.heat.groups | 0); showTip(e, `Группа ${r}, ${x * 5}–${x * 5 + 5} мс: ${(hv(hf, r, x) * L.heat.max).toFixed(2)} спайка на клетку`); };
$("lheat").onpointerleave = () => $("tip").style.display = "none";

/* ---------- команды и флаги ---------- */
const FL = [["Размер и сеть", { scale: "размер модели, % от полного гиппокампа крысы", "dg-scale": "размер зубчатой извилины, %", "n-groups": "групп CA3; каждое место памяти берёт свои", "n-patterns": "мест памяти", seed: "сид случайной части проводки и шума", "cortex-seed": "сид параметров клеток коры", threads: "потоков процессора", backend: "симулятор" }],
["Эта ночь", { "ec-memories": "файл с фактами ночи", "ec-codes": "клетки EC LII для каждого факта", "sleep-schedule": "какое место проигрывать в каждом событии", "n-swr": "событий в прогоне", "sleep-until": "до этого события сеть спит", "epoch-ms": "длина одного события, мс", "sleep-ca1-ec-gain": "усиление CA1 → EC LII во сне", "noise-seed": "новый шум со второй ночи, сид проводки тот же", "no-swr-rev": "только прямая вспышка, без обратной", "out-hdf5": "куда записать спайки" }],
["Обучение EC LII → EC LV", { "lii-lv-cov-eta": "скорость обучения η", "lii-lv-learn-until": "учить до этого события", "cov-win-pre": "окно спайков EC LII, мс", "cov-win-post": "окно спайков EC LV, мс", "eclii-lv-k": "входов из EC LII на клетку EC LV", "save-epoch-weights": "сохранять веса после каждого события", "no-stc-hook": "обучение CA1 → EC выключено", "no-mpfc-assoc": "обучение EC LV → mPFC выключено", stc: "режим многих событий сна" }],
["Проверка после сна", { "lesion-at": "отсюда CA1 отрезан от коры", "cue-from": "отсюда показывают подсказки", "cue-fracs": "доля клеток подсказки", "post-lesion-arms": "какие веса проверять: M выученные", repeats: "показов вопроса с новым шумом", "ec-cue-codes": "клетки вопроса" }],
["Какие области есть", { "ec-lii": "вход коры EC LII", "ec-lv": "выход коры EC LV", mpfc: "префронтальная кора", dg: "настоящая зубчатая извилина", "no-figures": "без рисунков" }],
["Связи", { "schaffer-k": "входов CA3 на клетку CA1", "schaffer-group-frac": "доля входов CA3 → CA1 из своей группы", "schaffer-w-scale": "множитель веса CA3 → CA1", "ca1-ec-group-frac": "доля входов клетки EC LII из группы CA1 того факта, в чей код она входит", "cortex-group-frac": "доля своей группы в связях коры", "ec-lii-k": "входов CA1 на клетку EC LII", "ec-ca3-k": "входов EC LII на клетку CA3", "ec-ca3-w": "вес EC LII → CA3", "ec-ca3-group-frac": "доля своей группы в EC LII → CA3", "mf-k": "мшистых входов на клетку CA3", "mf-group-frac": "доля своей группы в DG → CA3", "w-mf-sup": "вес DG → CA3, мВ", "w-ec-dg": "вес EC LII → DG", "w-eclii-lv": "начальный вес старого пути EC LII → EC LV, мВ", "w-ca1-lv": "вес CA1 → EC LV, мВ", "w-eclv-mpfc": "вес EC LV → mPFC, мВ", "dg-ec-cluster-sigma": "ширина местного входа клеток DG" }],
["Возбуждение и разброс", { het: "разброс параметров клеток и связей", "het-wcomp": "поправка возбуждающих весов на разброс", "dg-delay-jitter": "разброс задержек DG, мс", "pp-residual": "доля фонового входа DG", "ca3-drive-scale": "множитель фонового входа CA3", "ec-lii-ff-inhib": "вес торможения EC LII от CA1", "ec-lv-ff-inhib": "вес торможения EC LV от CA1", "ec-lv-ie-shift": "сдвиг тока клеток EC LV", "pattern-source": "куда подаётся образ факта", "place-field-sigma": "ширина поля клетки EC LII", "ec-pattern-base-rate": "фоновая частота входа, Гц", "ec-pattern-peak-rate": "добавка частоты для клеток кода, Гц", "ec-pattern-weight": "вес входа с образом" }]];
const CMD = { night: "Полная сеть на GPU-сервере. Набор hpc/flags/p67.flags, затем флаги бота. Если флаг повторяется, действует последний: в таблице стоит он.", codes: "Текст в клетки EC LII. Порядок: файл с текстами, клеток в коде, сид, файл ответа.", join: "Спайки всех ночей в веса. Порядок: файл весов, файлы ночей.", probe: "Вопрос к коре без гиппокампа. Те же флаги, что у ночи, плюс вопрос и число показов." };
let fk = "night"; const cmds = {};
function flags() {
  const s = L.st, have = Object.keys(CMD).filter(k => cmds[k]); $("lflags").hidden = !s?.ready; if (!s?.ready) return;
  $("lfset").textContent = `Настройки бота: size ${s.cfg.size}, mode ${s.cfg.mode}, rounds ${s.rounds}, groups ${s.groups}, thr ${s.thr}, seed ${s.seed}, модель ${s.model}.`;
  $("lfcmd").hidden = $("lfcopy").hidden = !have.length; if (!have.length) { $("lfk").innerHTML = $("lftab").tBodies[0].innerHTML = ""; $("lftab").hidden = true; $("lfd").textContent = "Команды появятся после первого сна."; return; }
  if (!cmds[fk]) fk = have[0];
  pick("lfk", have.map(k => [k, NAME[k][0]]), fk, v => { fk = v; flags(); });
  const e = cmds[fk], a = e.argv, m = new Map(); for (let i = 0; i < a.length; i++) if (a[i].startsWith("--")) { const v = []; while (a[i + 1] && !a[i + 1].startsWith("--")) v.push(a[++i]); m.set(a[i - v.length].slice(2), v.join(" ")); }
  $("lfd").textContent = CMD[fk]; $("lfcmd").textContent = (e.env ? e.env + " \\\n" : "") + a.join(" ");
  const row = (k, d) => `<tr><td><code>--${k}</code></td><td class="m" style="overflow-wrap:anywhere">${esc(m.get(k) || "включён")}</td><td>${d}</td></tr>`, known = new Set(FL.flatMap(g => Object.keys(g[1]))), rest = [...m.keys()].filter(k => !known.has(k) && k !== "final");
  $("lftab").hidden = fk === "codes" || fk === "join"; $("lftab").tBodies[0].innerHTML = FL.map(([t, g]) => { const ks = Object.keys(g).filter(k => m.has(k)); return ks.length ? `<tr><th colspan="3">${t}</th></tr>` + ks.map(k => row(k, g[k])).join("") : ""; }).join("") + rest.map(k => row(k, "")).join("");
}
$("lfcopy").onclick = () => navigator.clipboard.writeText($("lfcmd").textContent).then(() => { $("lfcopy").textContent = "Скопировано"; setTimeout(() => $("lfcopy").textContent = "Скопировать команду", 1500); });

/* ---------- журнал ---------- */
function log(e) {
  if (e.kind === "proc" && e.on) return;
  const li = document.createElement("li"); li.innerHTML = `<time>${clock(e.t)}</time><b>${e.kind === "edge" ? esc(NAME[e.a][0]) + " → " + esc(NAME[e.b][0]) : esc(NAME[e.node][0])}</b><span>${esc(e.text)}${e.secs ? `, ${dur(e.secs)}` : ""}${e.data ? `<br><code>${esc(e.data)}</code>` : ""}</span>`;
  $("llog").prepend(li); while ($("llog").children.length > 200) $("llog").lastChild.remove();
}

/* ---------- события: стрелки идут по очереди, чтобы глаз успевал ---------- */
function apply(e) {
  if (e.kind === "edge") { if (e.a === "tg") { L.turn = []; L.turnScores = []; } L.cur = e; L.node = null; if (!L.turn.some(x => x[0] === e.a && x[1] === e.b)) L.turn.push([e.a, e.b]); log(e); map(); now(); return true; }
  if (e.kind === "proc") { if (e.on) L.on[e.node] = e; else delete L.on[e.node]; log(e); typing(); map(); now(); }
  else if (e.kind === "msg") bubble(e);
  else if (e.kind === "state") { const { kind, t, ...s } = e; state(s); night(); }
  else if (e.kind === "night") { L.night = e; night(); map(); now(); stat(); }
  else if (e.kind === "scores") { L.turnScores.push(e); L.scores = e; pick("lturn", L.turnScores.map((x, i) => [i, `Подсказка ${i + 1}`]), L.turnScores.length - 1, v => { L.scores = L.turnScores[v]; scores(); }); scores(); }
  else if (e.kind === "cmd") { cmds[e.node] = e; flags(); }
  else if (e.kind === "code") { L.code = e; code(1); }
  else if (e.kind === "heat") { L.heat = e; heat(1); night(); }
  else if (e.kind === "clear") { for (const k in cmds) delete cmds[k]; Object.assign(L, { night: null, scores: null, code: null, heat: null, turn: [], turnScores: [], cur: null }); $("lchat").innerHTML = $("llog").innerHTML = $("lturn").innerHTML = ""; L.st = null; scores(); code(); heat(); map(); }
}
function play() {
  if (!q.length) { busy = false; if (L.cur) { L.cur = null; map(); now(); } return; }
  busy = true; const hold = apply(q.shift()); setTimeout(play, hold ? Math.max(60, 420 - 25 * q.length) : 0);
}
function hello(e) {
  q = []; for (const k in cmds) delete cmds[k]; $("lturn").innerHTML = ""; Object.assign(L, { st: null, on: {}, turn: [], turnScores: [], cur: null, night: null, scores: null, code: null, heat: null }); $("lchat").innerHTML = $("llog").innerHTML = "";
  state(e.state); e.msgs.forEach(bubble);
  for (const x of e.log) { log(x); if (x.kind === "proc") x.on ? L.on[x.node] = x : delete L.on[x.node]; else { if (x.a === "tg") L.turn = []; L.turn.push([x.a, x.b]); } }
  e.last.forEach(apply); if (!L.scores) scores(); if (!L.code) code(); if (!L.heat) heat(); night(); map(); now(); typing();
}
setInterval(() => { for (const x of document.querySelectorAll("#live [data-since]")) if (x.dataset.since) x.textContent = x.id ? dur(secs(x.dataset.since)) : `работает ${secs(x.dataset.since)} с`; }, 1000);

/* ---------- режим страницы ---------- */
const show = m => { $("live").hidden = m !== "live"; $("walk").hidden = m === "live"; for (const b of $("mode").children) b.setAttribute("aria-pressed", b.dataset.v === m); if (m === "live") stop(); else draw(); };
pick("mode", [["live", "Живой бот"], ["walk", "Разбор по шагам"]], "walk", show);
const lost = () => { $("lstat").innerHTML = "<b>Нет связи с сервером.</b> Запустите его в папке проекта: <code>.venv/bin/python tg_bot/viz/server.py</code> и откройте <code>http://127.0.0.1:8377</code>"; $("lset").hidden = $("lsay").hidden = $("lacts").hidden = true; };
if (location.protocol !== "file:") {
  show("live"); const s = new EventSource("/events");
  s.onmessage = m => { const e = JSON.parse(m.data); if (e.kind === "hello") return hello(e); q.push(e); if (!busy) play(); };
  s.onerror = lost;
} else { lost(); scores(); code(); heat(); map(); now(); $("lpre").hidden = $("lnight").hidden = $("lflags").hidden = true; }
new MutationObserver(() => { code(); }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => code());
}
