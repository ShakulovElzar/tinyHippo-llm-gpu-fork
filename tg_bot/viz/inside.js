{
let B = window.B, online = false, pub = false, left = false; const DEMOB = B;
const $ = i => document.getElementById(i), esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pick = (id, opts, cur, cb) => { $(id).innerHTML = opts.map(([v, t]) => `<button type="button" data-v="${v}" aria-pressed="${v == cur}">${t}</button>`).join(""); $(id).onclick = e => { const b = e.target.closest("button"); if (!b) return; for (const x of $(id).children) x.setAttribute("aria-pressed", x === b); cb(b.dataset.v); }; };
const BLUE = "#2450c8", ORANGE = "#ee7411", GREY = "#9aa8bb", PALE = "#dfe6ef", INK = "#22262e", MUTE = "#5b6472", RED = "#d8262c", N = 12005;
const raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)), u8 = raw, u16 = s => new Uint16Array(raw(s).buffer), i16 = s => new Int16Array(raw(s).buffer), u32 = s => new Uint32Array(raw(s).buffer);
const bits = (s, n) => { const a = raw(s), o = new Uint8Array(n); for (let i = 0; i < n; i++) o[i] = a[i >> 3] >> (7 - (i & 7)) & 1; return o; };
const num = (v, d = 2) => v.toFixed(d).replace(".", ",").replace("-", "−"), big = v => v.toLocaleString("ru");
const load = q => { const v = i16(q.v), o = new Float32Array(v.length); for (let i = 0; i < v.length; i++) o[i] = v[i] / 32767 * q.max; return o; };
/* холст с размерами в точках страницы, рисуется вдвое крупнее для резкости */
function draw(id, w, h) { const c = $(id); if (c.width !== w * 2) { c.width = w * 2; c.height = h * 2; } const g = c.getContext("2d"); g.setTransform(2, 0, 0, 2, 0, 0); g.clearRect(0, 0, w, h); g.font = '15px "Golos Text",sans-serif'; g.textBaseline = "alphabetic"; g.textAlign = "left"; g.globalAlpha = 1; return g; }
const middle = id => { const p = $(id).parentElement; if (!p.scrollLeft) p.scrollLeft = (p.scrollWidth - p.clientWidth) / 2; };      // телефон: столбики стоят в середине картинки
const text = (g, t, x, y, c = INK, a = "left", f) => { g.fillStyle = c; g.textAlign = a; if (f) { g.save(); g.font = f; } g.fillText(t, x, y); if (f) g.restore(); };
const cut = (g, t, w) => { if (g.measureText(t).width <= w) return t; while (t && g.measureText(t + "…").width > w) t = t.slice(0, -1); return t + "…"; };
const at = (c, e, w) => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * w, (e.clientY - r.top) / r.width * w]; };
const tip = (e, t) => { const b = $("tip"); b.hidden = !t; if (t) { b.innerHTML = t; b.style.left = Math.min(e.clientX + 14, innerWidth - 310) + "px"; b.style.top = e.clientY + 14 + "px"; } };

/* ---------- 1. код фразы ---------- */
let S, one = 0; const PH = ["Собака ест только лосося", "Кошка ест только лосося", "Чем кормить собаку?", "Я езжу на работу на мотороллере"];
function phrase(s, ru) { S = s.texts.map((t, i) => ({ ...t, ru: ru[i], e: load(t.emb), s: load(t.sig), on: bits(t.cells, N) })); S.w = load(s.w); one = 0; code(); }
function code() {
  const [a, b] = S; $("tsee").textContent = `Сейчас показаны фразы «${a.ru}» и «${b.ru}».`;
  $("tok").innerHTML = `<span style="border:0;padding-left:0;font-family:inherit">${esc(b.en)}</span>` + b.tokens.map(t => `<span>${esc(t.replace("##", "…"))}</span>`).join("");
  const cos = a.e.reduce((x, v, i) => x + v * b.e[i], 0); $("embt").textContent = `Каждый столбик изображает одно число. Синие столбики у второй фразы, серые у первой. Похожесть двух наборов: ${num(cos)}, где 1 значит «одинаковые», а 0 «ничего общего».`;
  let g = draw("emb", 1200, 170), m = Math.max(...a.e.map(Math.abs), ...b.e.map(Math.abs)); g.fillStyle = PALE; g.fillRect(0, 84, 1200, 2);
  for (let i = 0; i < 384; i++) { const x = 8 + i * 3.08; g.fillStyle = "#c0cad8"; g.fillRect(x, 85, 2.4, -a.e[i] / m * 80); g.fillStyle = BLUE; g.globalAlpha = .75; g.fillRect(x + .5, 85, 1.4, -b.e[i] / m * 80); g.globalAlpha = 1; }
  $("cells24").innerHTML = Array.from({ length: 24 }, (_, i) => `<button type="button" class="${b.on[i] ? "on" : ""}" aria-pressed="${i === one}" aria-label="Клетка ${i + 1}, ${b.on[i] ? "включена" : "молчит"}">${i + 1}</button>`).join(""); sum();
  g = draw("sig", 1200, 210); middle("sig"); const H = new Array(80).fill(0), lim = Math.max(...b.s.map(Math.abs)), bin = v => Math.min(79, Math.floor((v + lim) / 2 / lim * 80)); b.s.forEach(v => H[bin(v)]++); const hm = Math.max(...H), X = v => 20 + (v + lim) / 2 / lim * 1160;
  H.forEach((v, i) => { const mid = (i + .5) / 80 * 2 * lim - lim; g.fillStyle = mid >= b.thr ? BLUE : "#c0cad8"; g.fillRect(20 + i * 14.5, 176, 12.5, -v / hm * 150); }); g.fillStyle = RED; g.fillRect(X(b.thr), 14, 2, 164); text(g, `порог ${num(b.thr)}`, X(b.thr) + 8, 26, RED); text(g, "маленькая сумма: молчит", 20, 200, MUTE); text(g, "большая сумма: включается", 1180, 200, MUTE, "right"); text(g, "3 601 клетка", 1180, 60, BLUE, "right", '600 17px "Golos Text",sans-serif');
  let both = 0; g = draw("map", 1204, 610); for (let i = 0; i < N; i++) { const p = a.on[i], q = b.on[i]; both += p & q; g.fillStyle = p && q ? BLUE : q ? ORANGE : p ? "#c0cad8" : "#eef2f7"; g.fillRect((i % 155) * 7.77, (i / 155 | 0) * 7.77, 6.4, 6.4); }
  $("mapt").innerHTML = `Обе фразы включают по 3 601 клетке. Общих клеток <b>${big(both)}</b>, это ${Math.round(both / 36.01)} из 100. Новых включилось <b>${big(3601 - both)}</b>, столько же выключилось. У двух случайных фраз совпало бы около 30 из 100.`;
}
function sum() {
  const b = S[1], g = draw("sum", 1200, 200), w = S.w.subarray(one * 384, one * 384 + 384), c = [0]; for (let i = 0; i < 384; i++) c.push(c[i] + w[i] * b.e[i]); const end = b.s[one], m = Math.max(b.thr, ...c.map(Math.abs)) * 1.12, Y = v => 100 - v / m * 92, X = i => 20 + i * 2.7;
  g.fillStyle = PALE; g.fillRect(20, 99, 1040, 2); g.fillStyle = RED; g.fillRect(20, Y(b.thr), 1040, 2); text(g, "порог", 1066, Y(b.thr) + 5, RED);
  g.strokeStyle = b.on[one] ? BLUE : GREY; g.lineWidth = 2; g.beginPath(); c.forEach((v, i) => g[i ? "lineTo" : "moveTo"](X(i), Y(v))); g.stroke(); g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(X(384), Y(end), 6, 0, 7); g.fill(); let ty = Y(end) + 5; if (Math.abs(ty - Y(b.thr) - 5) < 18) ty = Y(b.thr) + 5 + (end >= b.thr ? -18 : 18); text(g, `сумма ${num(end)}`, 1066, ty, INK); text(g, "первое число", 20, 194, MUTE); text(g, "384-е число", 1056, 194, MUTE, "right");
  $("sumt").innerHTML = `Клетка ${one + 1}: сумма ${num(end)}, порог ${num(b.thr)}. <b>${b.on[one] ? "Клетка включилась" : "Клетка молчит"}.</b> Для первой фразы сумма была ${num(S[0].s[one])}, и клетка ${S[0].on[one] ? "включалась" : "молчала"}.`;
}
$("cells24").onclick = e => { const b = e.target.closest("button"); if (!b) return; one = [...$("cells24").children].indexOf(b); [...$("cells24").children].forEach((x, i) => x.setAttribute("aria-pressed", i === one)); sum(); };
$("tex").innerHTML = [["Поменять одно слово", 1], ["Тот же смысл, но вопрос", 2], ["Совсем другое", 3]].map(([t, i]) => `<button type="button" data-i="${i}">${t}</button>`).join("");
const preset = i => { $("ta").value = PH[0]; $("tb").value = PH[i]; phrase({ texts: [DEMOB.sig.texts[0], DEMOB.sig.texts[i]], w: DEMOB.sig.w }, [PH[0], PH[i]]); };
$("tex").onclick = e => { const b = e.target.closest("button"); if (b) { $("tmsg").textContent = ""; preset(+b.dataset.i); } };
$("two").onsubmit = e => { e.preventDefault(); const a = $("ta").value.trim(), b = $("tb").value.trim(); if (!a || !b) return; if (!online) return $("tmsg").textContent = "Для своих фраз нужен запущенный сервер. Готовые примеры работают и без него."; $("tmsg").innerHTML = '<span class="wait">Считаю, это около 15 секунд</span>'; fetch("/api/signal", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ a, b }) }); };

/* ---------- 2. сигналы ---------- */
const REG = [["dg", "Зубчатая извилина", "DG"], ["ca3", "CA3", "гиппокамп"], ["ca1", "CA1", "гиппокамп"], ["lii", "Вход коры", "EC LII"], ["lv", "Выход коры", "EC LV"]], T0 = 285, LEN = 150, ON = 15;
let fact = 0, mode = "sleep", rep = 1, ms = ON - 5, speed = 50, playing = false, M = {}, cellK = "best";
const fnow = () => mode === "ask" ? best() : fact, best = () => +Object.entries(B.q.score).sort((a, b) => b[1] - a[1])[0][0];
const order = own => { const a = [], b = []; own.forEach((v, i) => (v ? a : b).push(i)); const p = new Uint16Array(own.length); [...a, ...b].forEach((c, i) => p[c] = i); return { p, n: a.length }; };
const slice = (d, i) => { const s = u32(d.at), a = s[i], b = s[i + 1]; return { ms: u8(d.ms).subarray(a, b), cell: u16(d.cell).subarray(a, b) }; };
const events = f => B.ev.map((e, i) => e === f ? i : -1).filter(i => i >= 0);
function pickMovie() {
  M = {}; const f = fnow(), ev = events(f).filter(i => i >= B.start), i = Math.min(rep, ev.length) - 1; $("rep").max = mode === "ask" ? B.q.n : ev.length;
  for (const [r] of REG) {
    const src = mode === "ask" ? B.q.movie[r] : B.movie[r]; if (!src) { M[r] = null; continue; }
    const own = mode === "ask" ? r === "lii" ? bits(src.own, B.movie[r].shown) : Uint8Array.from(u8(B.q.homes), h => +(h === B.q.team[f])) : bits(src.own[f] ?? "", src.shown), o = order(own), d = slice(src, mode === "ask" ? rep - 1 : ev[i] - B.start);
    M[r] = { own, ...o, ...d };
  }
  $("repn").textContent = mode === "ask" ? `Показ ${rep} из ${B.q.n}` : `Повтор ${rep} из ${ev.length}`; words(); movie();
}
function words() {
  const ask = mode === "ask", ru = B.ru[fnow()]; document.querySelector("#run .fsel").parentElement.hidden = ask;
  $("runp").innerHTML = ask ? `Последний вопрос: «${esc(B.qru)}». Гиппокамп отключён, работает только кора. Синим вверху отмечены клетки вопроса на входе и группа факта, который отозвался сильнее всех: «${esc(ru)}».` : `Один повтор факта во сне. Он длится меньше полсекунды, здесь время замедлено. Синие клетки вверху каждого отдела относятся к выбранному факту, остальные серые.`;
  $("mkey").innerHTML = `<span><i style="background:${BLUE}"></i>${ask ? "клетки вопроса и группа лучшего факта" : "клетки выбранного факта"}</span><span><i style="background:${MUTE}"></i>остальные клетки</span><span><i style="background:${PALE}"></i>молчит</span>`;
  if (ask) {
    const s = Object.entries(B.q.more).sort((a, b) => b[1] - a[1]); $("when").innerHTML = s.slice(0, 4).map(([i, v]) => `<li><b>${v >= 0 ? "+" : "−"}${num(Math.abs(v))} сигнала на клетку</b>${esc(B.ru[i])}</li>`).join("");
    $("whent").textContent = `На глаз кора отвечает почти одинаково на любой вопрос, поэтому смотрят на разницу с обычным ответом. Здесь показаны 4 группы с самой большой разницей в среднем за ${B.q.n} показов. У остальных групп она меньше или ниже нуля.`; return;
  }
  const NAME = { dg: "Зубчатая извилина", ca3: "CA3", ca1: "CA1", lii: "Вход коры", lv: "Выход коры" }, rows = [];
  for (const [r] of REG) { const c = B.movie[r]?.curve[fact]; if (!c || r === "dg") continue; const j = c[0].findIndex((v, i) => i * B.step >= ON && v >= .3 && v >= 5 * c[1][i]); if (j >= 0) rows.push([j * B.step - ON, r, c[0][j], c[1][j]]); }
  $("when").innerHTML = rows.sort((a, b) => a[0] - b[0]).map(([t, r, a, b]) => `<li><b>${t <= 0 ? "Сразу" : `Через ${t} мс`}: ${NAME[r]}</b>${b > .02 ? `${r === "lii" ? "Клетки" : "Группа"} факта в ${Math.round(a / b)} раз активнее остальных` : "Включилась группа факта, остальные ещё молчат"}.</li>`).join("");
  $("whent").textContent = (B.movie.dg ? "Зубчатая извилина во сне почти молчит: толчок приходит сразу в группу CA3. Потом вспышка расходится, и включаются остальные группы. " : "Для этой ночи записана только кора: ночь прошла до того, как появилась эта страница. ") + "Группа факта на выходе коры успевает ответить раньше остальных, и как раз в это окно учатся связи.";
}
const CW = 206, GAP = 42, DOT = 9.6;
function arrow(g, p, act, up) { const q = Math.min(1, act / 160), [x, y] = p.at(-1); g.strokeStyle = g.fillStyle = q > .04 ? `rgba(238,116,17,${.35 + .65 * q})` : "#cdd6e2"; g.lineWidth = 2 + 2 * q; g.beginPath(); p.forEach((v, i) => g[i ? "lineTo" : "moveTo"](...v)); g.stroke(); g.beginPath(); if (up) { g.moveTo(x, y - 9); g.lineTo(x - 8, y + 2); g.lineTo(x + 8, y + 2); } else { g.moveTo(x + 10, y); g.lineTo(x - 2, y - 8); g.lineTo(x - 2, y + 8); } g.fill(); }
function movie() {
  const g = draw("mv", 1200, 428), now = Math.floor(ms); $("clock").textContent = `${mode === "ask" ? ms < ON ? "До вопроса" : "После вопроса" : ms < ON ? "До повтора" : "Идёт повтор"}: ${num(Math.abs(ms - ON), 0)} мс`;
  REG.forEach(([r, name, sub], k) => {
    const x = k * (CW + GAP), m = M[r]; text(g, name, x, 18, INK, "left", '600 16px "Golos Text",sans-serif'); text(g, sub, x, 37, MUTE, "left", '14px "Golos Text",sans-serif');
    if (!m) { g.fillStyle = "#f3f5f8"; g.fillRect(x, 50, 192, 340); text(g, mode === "ask" ? "отключён" : "нет записи", x + 96, 225, MUTE, "center"); return; }
    const all = m.own.length, lit = new Float32Array(all); let act = 0; for (let i = 0; i < m.ms.length; i++) { const d = ms - m.ms[i]; if (d >= 0 && d < 7) { lit[m.cell[i]] = Math.max(lit[m.cell[i]], 1 - d / 7); act++; } }
    const gap = m.n && m.n < all ? 8 : 0;
    for (let c = 0; c < all; c++) { const p = m.p[c], cx = x + (p % 20) * DOT + 4, cy = 56 + (p / 20 | 0) * DOT + (p >= m.n ? gap : 0), o = m.own[c], v = lit[c]; g.fillStyle = o ? "#c9d6f6" : PALE; g.beginPath(); g.arc(cx, cy, 3.2, 0, 7); g.fill(); if (v) { g.globalAlpha = Math.min(1, v + .15); g.fillStyle = o ? BLUE : MUTE; g.beginPath(); g.arc(cx, cy, 3.2 + v * 1.5, 0, 7); g.fill(); g.globalAlpha = 1; } }
    if (k < 4 && M[REG[k + 1][0]]) { const ax = x + 197, learn = k === 3 && mode === "sleep"; if (learn) { g.strokeStyle = GREY; g.lineWidth = 2; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(ax, 215); g.lineTo(ax + 44, 215); g.stroke(); g.setLineDash([]); text(g, "учится", ax + 22, 205, MUTE, "center", '13px "Golos Text",sans-serif'); } else arrow(g, [[ax, 215], [ax + 34, 215]], act); }
    if (r === "ca1" && M.lv) arrow(g, [[x + 96, 402], [x + 96, 418], [x + 2 * (CW + GAP) + 96, 418], [x + 2 * (CW + GAP) + 96, 410]], act, true);
  }); raster();
}
const RX = v => 150 + v / LEN * 1040; let rasKey = "", rasImg;
function raster() {
  const key = [mode, fnow(), rep, B.night, B.qru].join(); if (key !== rasKey) {
    rasKey = key; const g = draw("ras", 1200, 400); 
    REG.forEach(([r, name], k) => { const y = 8 + k * 72, m = M[r]; g.fillStyle = "#f6f8fb"; g.fillRect(150, y, 1040, 66); text(g, name, 0, y + 30, INK); if (!m) return text(g, mode === "ask" ? "отключён" : "нет записи", 160, y + 38, MUTE);
      if (mode === "sleep" && k > 2) { const [a, b] = r === "lii" ? [0, 120] : [30, 50]; g.fillStyle = "#ffe9d6"; g.fillRect(RX(ON + a), y, RX(b) - RX(a), 66); }
      for (const o of [0, 1]) { g.fillStyle = o ? BLUE : "#8d9aad"; for (let i = 0; i < m.ms.length; i++) if (m.own[m.cell[i]] === o) g.fillRect(RX(m.ms[i]), y + 1 + m.p[m.cell[i]] / m.own.length * 63, o ? 3 : 2, o ? 2.4 : 1.6); } });
    for (let t = 0; t <= 120; t += 20) text(g, t ? `${t}` : mode === "ask" ? "вопрос" : "начало повтора", RX(ON + t), 384, MUTE, "center"); text(g, "мс", 1190, 384, MUTE, "right"); if (mode === "sleep") { g.fillStyle = "#ffe9d6"; g.fillRect(0, 372, 14, 14); text(g, "учится здесь", 20, 384, MUTE); }
    rasImg = document.createElement("canvas"); rasImg.width = $("ras").width; rasImg.height = $("ras").height; rasImg.getContext("2d").drawImage($("ras"), 0, 0);
  }
  const g = draw("ras", 1200, 400); g.drawImage(rasImg, 0, 0, 1200, 400); g.fillStyle = RED; g.fillRect(RX(ms), 2, 2, 364);
}
/* общие часы для фильма и для одной клетки */
let last = 0; const run = { mv: false, nv: false };
function loop(t) { const dt = Math.min(60, t - last); last = t; if (run.mv) { ms += dt / speed; if (ms >= LEN) ms = 0; movie(); } if (run.nv) { nms += dt / speed; if (nms >= LEN) { nms = 0; const r = $("nrep"); if (nmode === "sleep") { if (+r.value < +r.max) r.value = +r.value + 1; else stop("nv"); } else r.value = +r.value % +r.max + 1; neuronPick(); } else neuron(); } if (run.wv && t - wt > 260) { wt = t; if (+$("wr").value < +$("wr").max) { $("wr").value++; weights(); } else stop("wv"); } if (run.mv || run.nv || run.wv) requestAnimationFrame(loop); }
const BT = { mv: "play", nv: "nplay", wv: "wplay" }, stop = k => { run[k] = false; $(BT[k]).textContent = "Пуск"; }, start = k => { const idle = !run.mv && !run.nv && !run.wv; run[k] = true; $(BT[k]).textContent = "Пауза"; if (idle) { last = performance.now(); requestAnimationFrame(loop); } };
$("play").onclick = () => run.mv ? stop("mv") : start("mv");
const drag = (id, set) => { const c = $(id); c.onpointerdown = c.onpointermove = e => { if (e.type === "pointermove" && !e.buttons) return; set(Math.max(0, Math.min(LEN - 1, (at(c, e, 1200)[0] - 150) / 1040 * LEN))); }; };
drag("ras", v => { stop("mv"); ms = v; movie(); });
$("rep").oninput = () => { rep = +$("rep").value; pickMovie(); };

/* ---------- 3. одна клетка ---------- */
const zero = () => B.before ? `Перед ночью ${B.before + 1}` : "До сна";
let nmode = "sleep", nms = ON, NC, NQ, NS, NO, NP;
function neuronPick() {
  const f = fact, i = B.cells.findIndex(c => c.fact === f && c.kind === cellK), c = NC = B.cells[i], r = +$("nrep").value, U = B.ev.length, ev = events(f); NQ = B.q?.cells[i]; c.W ??= u8(c.w);
  const e = nmode === "ask" ? r - 1 : r ? ev[r - 1] : -1, src = nmode === "ask" ? NQ : c; NP = e;
  NS = e < 0 ? { ms: [], cell: [] } : slice(src.spk, e); NO = e < 0 ? { ms: [] } : slice(src.out, e);
  const after = nmode === "ask" ? U : e + 1, W = u => Array.from(c.W.subarray(u * 200, u * 200 + 200), v => .1 + v / 255 * 1.8); NC.now = W(after); NC.was = W(Math.max(0, nmode === "ask" ? U : e)); NC.start = W(0);
  const mean = (a, x, y) => a.slice(x, y).reduce((p, q) => p + q, 0) / (y - x), own = mean(NC.now, 0, c.own), oth = mean(NC.now, c.own, 200), up = NC.now.filter((v, j) => v > NC.was[j] + .01).length, dn = NC.now.filter((v, j) => v < NC.was[j] - .01).length;
  $("nrepn").textContent = nmode === "ask" ? `Показ вопроса ${r} из ${B.q.n}` : r ? `После повтора ${r} из ${ev.length}` : zero();
  if (nmode === "ask") { const [a, b, x, y] = NQ.sum, d = Math.round(((x + y) / (a + b) - 1) * 100); $("nfacts").innerHTML = `<div><span class="num">${num(a + b, 1)}</span><p>получила бы клетка от этого вопроса с одинаковыми связями, как до сна</p></div><div><span class="num">${num(x + y, 1)}</span><p>получает она теперь</p></div><div><span class="num">${d >= 0 ? "+" : "−"}${Math.abs(d)}%</span><p>${d >= 0 ? "прибавка от выученных связей" : "связи глушат этот вопрос"}</p></div>`;
    $("ntxt").textContent = `Вопрос: «${B.qru}». Клетка складывает сигналы, и каждый сигнал умножается на силу своей связи. ${f === best() ? "Эта группа отозвалась на вопрос сильнее всех. Это ещё не значит, что факт верный: память назовёт его, только если оценка дойдёт до порога." : `Это группа другого факта. Сильнее всего на вопрос отвечает группа факта «${B.ru[best()]}», выбери его в списке и сравни.`}`; }
  else { $("nfacts").innerHTML = `<div><span class="num">${num(own)}</span><p>средняя сила ${c.own} связей от клеток факта</p></div><div><span class="num">${num(oth)}</span><p>средняя сила остальных ${200 - c.own} связей</p></div><div><span class="num">${up} и ${dn}</span><p>столько связей усилилось и ослабло за этот повтор</p></div>`;
    $("ntxt").textContent = r ? `Сигналов от входов за это время: ${NS.ms.length}. Сигналов самой клетки: ${NO.ms.length}, из них в окно учёбы: ${c.y[e]}. Между повторами этого факта связи двигают и другие факты: клетки у них общие.` : B.before ? "Такими связи были перед этими ночами. Сдвинь ползунок на первый повтор." : "До сна все связи одинаковой силы. Сдвинь ползунок на первый повтор."; }
  $("ntech").innerHTML = `Клетка EC LV № ${c.id}. Во сне её включает CA1, эти 200 связей (EC LII → EC LV) только учатся. На вопрос отвечают уже они. Сумма в режиме вопроса: спайки входа за 0–120 мс, умноженные на вес, без проводимости и порога самой клетки. Веса от 0.1 до 1.9.`;
  neuron();
}
const IY = j => 24 + j * 2.36 + (j >= NC.own ? 14 : 0), CX = 760, CY = 262;
function neuron() {
  const g = draw("nv", 1200, 700), c = NC, on = nmode === "ask" ? bits(NQ.on, 200) : null; text(g, `От клеток факта: ${c.own}`, 34, 15, BLUE); 
  const cur = (j, t) => { const y = IY(j), u = 1 - t, a = 330, b = 480; return [u * u * u * 40 + 3 * u * u * t * a + 3 * u * t * t * b + t * t * t * CX, u * u * u * y + 3 * u * u * t * y + 3 * u * t * t * CY + t * t * t * CY]; };
  for (const p of [1, 0]) for (let j = p ? c.own : 0; j < (p ? 200 : c.own); j++) { const w = c.now[j]; g.strokeStyle = p ? GREY : BLUE; g.globalAlpha = .12 + .3 * w; g.lineWidth = .2 + w * w * 1.1; g.beginPath(); g.moveTo(40, IY(j)); g.bezierCurveTo(330, IY(j), 480, CY, CX, CY); g.stroke(); }
  g.globalAlpha = 1; for (let j = 0; j < 200; j++) { g.fillStyle = on?.[j] ? ORANGE : j < c.own ? BLUE : GREY; g.fillRect(30, IY(j) - .8, 10, 1.7); }
  for (let i = 0; i < NS.ms.length; i++) { const d = nms - NS.ms[i]; if (d < 0 || d > 9) continue; const j = NS.cell[i], [x, y] = cur(j, d / 9); g.fillStyle = ORANGE; g.beginPath(); g.arc(x, y, 3 + c.now[j] * 2, 0, 7); g.fill(); }
  let hot = 0, n = 0; for (const t of NO.ms) { const d = nms - t; if (d >= 0) n++; if (d >= 0 && d < 8) hot = Math.max(hot, 1 - d / 8); }
  g.fillStyle = "#fff"; g.beginPath(); g.arc(CX + 60, CY, 64 + hot * 8, 0, 7); g.fill(); g.fillStyle = ORANGE; g.globalAlpha = hot; g.fill(); g.globalAlpha = 1; g.strokeStyle = hot ? ORANGE : BLUE; g.lineWidth = 3; g.stroke(); text(g, `${n}`, CX + 60, CY + 4, INK, "center", '600 34px "Golos Text",sans-serif'); text(g, n % 10 === 1 && n % 100 !== 11 ? "сигнал" : n % 10 > 1 && n % 10 < 5 && (n < 10 || n > 20) ? "сигнала" : "сигналов", CX + 60, CY + 26, INK, "center");
  text(g, "Клетка выхода коры", CX + 60, CY - 92, INK, "center", '600 17px "Golos Text",sans-serif'); { text(g, nmode === "ask" ? "Сейчас её включают эти связи" : "Сейчас её включает гиппокамп,", CX + 145, CY - 4, MUTE); if (nmode !== "ask") text(g, "а эти связи только учатся", CX + 145, CY + 18, MUTE); }
  text(g, `От остальных клеток: ${200 - c.own}`, 34, 530, MUTE);
  /* запись того же времени */
  g.fillStyle = "#f6f8fb"; g.fillRect(150, 550, 1040, 84); g.fillRect(150, 640, 1040, 26); if (nmode === "sleep") { g.fillStyle = "#ffe9d6"; g.fillRect(RX(ON), 550, RX(120) - RX(0), 84); g.fillRect(RX(ON + 30), 640, RX(20) - RX(0), 26); }
  text(g, "Сигналы входов", 0, 596, INK); text(g, "Сигналы клетки", 0, 658, INK); for (let i = 0; i < NS.ms.length; i++) { g.fillStyle = NS.cell[i] < c.own ? BLUE : "#8d9aad"; g.fillRect(RX(NS.ms[i]), 552 + NS.cell[i] / 200 * 78, 4, 3); } g.fillStyle = INK; for (const t of NO.ms) g.fillRect(RX(t), 643, 3, 20);
  for (let t = 0; t <= 120; t += 20) text(g, t ? `${t}` : nmode === "ask" ? "вопрос" : "начало повтора", RX(ON + t), 688, MUTE, "center"); text(g, "мс", 1190, 688, MUTE, "right"); g.fillStyle = RED; g.fillRect(RX(nms), 546, 2, 124);
}
$("nplay").onclick = () => { if (run.nv) return stop("nv"); if (nmode === "sleep" && +$("nrep").value === +$("nrep").max && nms >= LEN - 1 || $("nrep").value === "0") { $("nrep").value = 1; nms = 0; neuronPick(); } start("nv"); };
$("nrep").oninput = () => neuronPick();
{ const c = $("nv"); c.onpointermove = e => { const [x, y] = at(c, e, 1200); if (e.buttons && y > 545) { stop("nv"); nms = Math.max(0, Math.min(LEN - 1, (x - 150) / 1040 * LEN)); return neuron(); } const j = x < 330 && y < 520 ? Array.from({ length: 200 }, (_, i) => i).reduce((a, b) => Math.abs(IY(b) - y) < Math.abs(IY(a) - y) ? b : a) : -1; tip(e, j >= 0 && `Связь ${j + 1}, ${j < NC.own ? "клетка факта" : "другая клетка"}<br>Сила ${num(NC.now[j])}, до сна 1,00`); }; c.onpointerdown = c.onpointermove; c.onpointerleave = e => tip(e, ""); }

/* ---------- 4. связи ---------- */
let wt = 0; $("wplay").onclick = () => { if (run.wv) return stop("wv"); if ($("wr").value === $("wr").max) $("wr").value = 0; start("wv"); };
const heat = v => { const t = Math.max(-1, Math.min(1, (v - 1) / .16)), a = [241, 244, 248], b = t > 0 ? [36, 80, 200] : [238, 116, 17]; return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * Math.abs(t))).join()})`; };
function weights() {
  const u = +$("wr").value, U = B.ev.length, F = B.facts.length, f = fact, e = u ? B.ev[u - 1] : -1; $("wn").textContent = u ? `Повтор ${u} из ${U}` : zero(); $("wnow").textContent = u ? `Сейчас повторяется: «${B.ru[e]}»` : B.before ? "Ползунок в начале" : "Повторов ещё не было";
  let g = draw("wl", 680, 340), all = B.link.flatMap(l => l.map((r, i) => r[i])), lo = Math.min(.95, ...all), hi = Math.max(1.1, ...all), X = i => 46 + i / U * 520, Y = v => 306 - (v - lo) / (hi - lo) * 276; for (let v = Math.ceil(lo * 20) / 20; v <= hi + .001; v += .05) { g.fillStyle = Math.abs(v - 1) < .01 ? "#b7c3d3" : "#e8edf4"; g.fillRect(46, Y(v), 520, 1.5); text(g, num(v), 38, Y(v) + 5, MUTE, "right", '14px "Golos Text",sans-serif'); }
  for (const i of [...Array(F).keys()].filter(i => i !== f).concat(f)) { g.strokeStyle = i === f ? BLUE : i === e ? ORANGE : "#b9c4d2"; g.lineWidth = i === f || i === e ? 3 : 1.5; g.beginPath(); for (let k = 0; k <= u; k++) g[k ? "lineTo" : "moveTo"](X(k), Y(B.link[k][i][i])); g.stroke(); g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(X(u), Y(B.link[u][i][i]), i === f || i === e ? 5 : 3, 0, 7); g.fill(); }
  const v = B.link[u][f][f]; text(g, num(v, 3), X(u) + 10, Y(v) - 8, BLUE, "left", '600 16px "Golos Text",sans-serif'); text(g, zero().toLowerCase(), 46, 330, MUTE); text(g, "конец ночи", 566, 330, MUTE, "right");
  g = draw("wm", 520, 360); const s = Math.min(30, 292 / F), x0 = 200, y0 = 46; text(g, "к группе факта", x0, 16, MUTE); text(g, "от клеток", x0 - 8, 36, MUTE, "right"); for (let i = 0; i < F; i++) { g.font = '13px "Golos Text",sans-serif'; text(g, cut(g, `${i + 1}. ${B.ru[i]}`, x0 - 10), x0 - 8, y0 + i * s + s * .65, i === f ? BLUE : INK, "right"); text(g, i + 1, x0 + i * s + s / 2, 38, i === f ? BLUE : MUTE, "center"); for (let j = 0; j < F; j++) { g.fillStyle = heat(B.link[u][i][j]); g.fillRect(x0 + j * s, y0 + i * s, s - 2, s - 2); } }
  if (e >= 0) { g.strokeStyle = INK; g.lineWidth = 2; g.strokeRect(x0 + e * s, y0 + e * s, s - 2, s - 2); }
  $("wtxt").innerHTML = `Синий квадрат: связи крепче, чем до первого сна. Оранжевый: слабее. По диагонали стоят связи факта со своей группой. После первой ночи она обычно синяя. Факт «${esc(B.ru[f])}»: к своей группе ${num(v, 3)}, от чужих клеток к этой же группе ${num(B.rest[u][f], 3)}. Важна именно разница между ними.`;
  g = draw("wh", 1200, 230); middle("wh"); const h = B.hist[u], cap = .36; h.forEach((p, i) => { const x = 40 + i * 31.4, y = Math.min(1, p / cap) * 165; g.fillStyle = i >= 18 ? BLUE : ORANGE; if (!u) g.fillStyle = GREY; g.fillRect(x, 196, 29, -y); if (p > .005) text(g, p >= .995 ? "100%" : num(p * 100, p < .1 ? 1 : 0) + "%", x + 14.5, 190 - y, MUTE, "center", '13px "Golos Text",sans-serif'); }); for (const v of [.1, .5, 1, 1.5, 1.9]) text(g, num(v, 1), 40 + (v - .1) / 1.8 * 1130, 218, MUTE, "center");
}
$("wr").oninput = weights;
{ const c = $("wm"); c.onpointermove = e => { const [x, y] = at(c, e, 520), F = B.facts.length, s = Math.min(30, 292 / F), j = Math.floor((x - 200) / s), i = Math.floor((y - 46) / s); tip(e, i >= 0 && j >= 0 && i < F && j < F && `От клеток «${esc(B.ru[i])}»<br>к группе «${esc(B.ru[j])}»: ${num(B.link[+$("wr").value][i][j], 3)}`); }; c.onpointerleave = e => tip(e, ""); }

/* ---------- 5. забывание ---------- */
const FG = DEMOB.forget, avg = k => FG.right.reduce((a, r) => a + r[k], 0) / FG.right.length, pc = v => Math.round(v * 100) + "%", night2 = FG.at.indexOf(30), L2 = k => [FG.link[k][night2], FG.link[k].at(-1)];
const CASE = {
  btn: ["Нажали «Забыть»", ["Вычеркнута", "Факта больше нет в списке"], ["Не изменились", "Команда к ним не прикасается"], ["Факт больше не назовёт", "Кора может узнать клетки, но бот её не слушает"], "Факт пропадает из ответов сразу. Команда не трогает связи, и след внутри остаётся. На вопрос о нём память может по ошибке назвать другой факт. Поэтому «Забыть» здесь означает «больше не говорить», а не «стереть»."],
  time: ["Прошло время без сна", ["На месте", ""], ["Не изменились", "В модели они не слабеют сами"], ["Как раньше", "Вопросы тоже ничего не меняют"], "У живого мозга связи без повторов со временем слабеют. В этой модели такого нет: днём, без сна, память может стоять сколько угодно и не меняться."],
  skip: ["Ночь с новыми фактами, старый не повторяли", ["На месте", ""], [`${num(L2("A2")[0], 3)} → ${num(L2("A2")[1], 3)}`, "То есть почти не изменились"], [`${pc(avg(3))} → ${pc(avg(4))}`, "Верных ответов стало меньше"], "Вот настоящее забывание. Средний вес связей почти не изменился, но другие факты стали чаще побеждать в сравнении. Можно ли такой факт вернуть, не проверяли. В боте так бывает только с вычеркнутыми фактами: всё, что есть в списке, он повторяет каждую ночь."],
  keep: ["Ночь с новыми фактами, старый повторяли", ["На месте", ""], [`${num(L2("A1")[0], 3)} → ${num(L2("A1")[1], 3)}`, `От чужих клеток: ${num(FG.rest.A1[night2], 2)} → ${num(FG.rest.A1.at(-1), 2)}`], [`${pc(avg(1))} → ${pc(avg(2))}`, "Верных ответов стало больше"], "Свои связи даже немного ослабли, зато чужие ослабли намного сильнее. Разница выросла, и факт узнаётся лучше. Поэтому бот каждую ночь повторяет все факты заново."] };
const fcase = k => { const [, a, b, c, t] = CASE[k]; $("fout").innerHTML = [["Запись", a], ["Связи со своей группой", b], ["Ответ на вопрос", c]].map(([n, [x, y]]) => `<div><small>${n}</small><b>${x}</b><small>${y}</small></div>`).join(""); $("ftxt").textContent = t; };
pick("fcase", Object.entries(CASE).map(([k, v]) => [k, v[0]]), "btn", fcase); fcase("btn");
{ const m = i => FG.voice.reduce((a, r) => a + r[i], 0) / FG.voice.length, row = (n, v, c) => `<div><span>${n}</span><span><i style="background:${c};width:${v / .05 * 80}%"></i>${num(v, 3)}</span></div>`; $("voice").innerHTML = `<b>Оценка нужного факта</b>${row("после первой ночи", m(1), BLUE)}${row("после второй ночи", m(2), BLUE)}<b style="margin-top:8px">Оценка самого сильного соперника</b>${row("после первой ночи", m(3), ORANGE)}${row("после второй ночи", m(4), ORANGE)}`; }
const slope = () => { const g = draw("slope", 1200, 330); [["Старые, повторяли", 1], ["Старые, не повторяли", 3], ["Новые", 5]].forEach(([n, c], k) => { const x0 = 60 + k * 400, x1 = x0 + 230, Y = v => 270 - v * 210, col = k === 1 ? ORANGE : BLUE; text(g, n, x0, 24, INK, "left", '600 17px "Golos Text",sans-serif'); for (const v of [0, .5, 1]) { g.fillStyle = "#e8edf4"; g.fillRect(x0, Y(v), 230, 1.5); if (!k) text(g, pc(v), x0 - 8, Y(v) + 5, MUTE, "right"); }
  const line = (a, b, w, s) => { g.strokeStyle = s; g.lineWidth = w; g.beginPath(); g.moveTo(x0, Y(a)); g.lineTo(x1, Y(b)); g.stroke(); }; for (const r of FG.right) line(r[c], r[c + 1], 1.5, "#c3cdd9"); line(avg(c), avg(c + 1), 4, col); for (const [x, v] of [[x0, avg(c)], [x1, avg(c + 1)]]) { g.fillStyle = col; g.beginPath(); g.arc(x, Y(v), 6, 0, 7); g.fill(); } text(g, `${pc(avg(c))} → ${pc(avg(c + 1))}`, x1 + 14, Y(avg(c + 1)) + 6, INK, "left", '600 17px "Golos Text",sans-serif'); text(g, "после 1-й ночи", x0, 300, MUTE); text(g, "после 2-й", x1, 300, MUTE, "right"); }); }; slope();

/* ---------- вся страница ---------- */
function all() {
  $("src").textContent = B === DEMOB ? "Сейчас показана готовая память из 10 фактов." : `Сейчас показана ${pub ? "общая память всех гостей" : "твоя память"}: ночей ${B.night}, фактов ${B.now.length}.${B.before ? ` Показаны последние ночи: с ${B.before + 1}-й по ${B.night}-ю.` : ""} После сна и новых вопросов страница обновляется сама.`;
  if (!B.now.includes(fact)) fact = B.now[0]; if (mode === "ask" && !B.q) mode = "sleep"; if (nmode === "ask" && !B.q) nmode = "sleep";
  document.querySelectorAll(".fsel").forEach(s => { s.innerHTML = B.now.map(i => `<option value="${i}">${esc(B.ru[i])}</option>`).join(""); s.value = fact; });
  const M2 = [["sleep", "Сон: повтор факта"], ...B.q ? [["ask", "Ответ на вопрос"]] : []]; pick("mode", M2, mode, v => { mode = v; rep = 1; $("rep").value = 1; ms = ON - 5; pickMovie(); }); pick("nmode", [["sleep", "Во сне"], ...B.q ? [["ask", "На вопрос"]] : []], nmode, v => { nmode = v; range(); neuronPick(); });
  $("wr").max = B.ev.length; $("wr").value = B.ev.length; rep = 1; $("rep").value = 1; rasKey = ""; $("rep").disabled = false; range(); pickMovie(); neuronPick(); weights();
  $("fshare").textContent = `Одну и ту же клетку включают разные факты: ${Math.round(B.shared * 100)}% клеток любого факта работают ещё хотя бы на один другой. Стирания конкретного факта в модели просто нет, команда убирает только запись. С сервера сайта факт исчезает полностью, если нажать «Стереть всё».${left ? " Сейчас файлы последней ночи ещё лежат на компьютере с видеокартой: он не ответил, когда их удаляли. Сервер сам попробует ещё раз." : ""} То, что получил Claude, хранит Anthropic по своим правилам.`;
  const seen = [...new Set(Object.values(B.movie).map(m => m.shown))].sort((a, b) => b - a); $("nshow").textContent = `Показана выборка: по ${seen.join(" или ")} клеток из каждого отдела.`; for (const p of document.querySelectorAll(".pub")) p.hidden = !pub;
}
const range = () => { const r = $("nrep"); r.min = nmode === "ask" ? 1 : 0; r.max = nmode === "ask" ? B.q.n : events(fact).length; r.value = nmode === "ask" ? 1 : r.max; nms = ON + 48; };
document.querySelectorAll(".fsel").forEach(s => s.onchange = () => { fact = +s.value; document.querySelectorAll(".fsel").forEach(x => x.value = fact); rep = 1; $("rep").value = 1; range(); pickMovie(); neuronPick(); weights(); });
pick("speed", [[20, "Быстрее"], [50, "В 50 раз медленнее"], [200, "Совсем медленно"]], speed, v => speed = +v); pick("nk", [["best", "Способная клетка"], ["mid", "Обычная клетка"]], cellK, v => { cellK = v; neuronPick(); });
let lvl = 1; try { lvl = +localStorage.lvl || 1; } catch {} const setLvl = v => { document.body.dataset.l = v; try { localStorage.lvl = v; } catch {} }; pick("lvl", [[1, "Просто"], [2, "Подробнее"], [3, "Как учёному"]], lvl, setLvl); setLvl(lvl);
fact = 2; preset(1); all();
const fresh = () => fetch("/brain.json").then(r => r.json()).then(b => { if (b.ev) { b.ru = b.ru.map((t, i) => DEMOB.ru[DEMOB.facts.indexOf(b.facts[i])] ?? t); B = b; } else B = DEMOB; all(); }).catch(() => {});
if (location.protocol !== "file:") { const s = new EventSource("/events"); s.onmessage = m => { const e = JSON.parse(m.data); if (e.kind === "hello") { online = true; pub = e.state.public; left = e.state.left; fresh(); } else if (e.kind === "state") { if (left !== e.left) { left = e.left; all(); } } else if (["heat", "scores", "clear"].includes(e.kind)) { if (e.kind === "clear") preset(1); fresh(); } else if (e.kind === "signal") { if (e.error) $("tmsg").textContent = "Не получилось: " + e.error; else { $("tmsg").textContent = ""; phrase(e, e.ru); } } }; s.onerror = () => online = false; } else $("home").href = "index.html";
document.fonts?.ready.then(() => { rasKey = ""; slope(); code(); movie(); neuron(); weights(); });
if (location.hash) document.querySelector(location.hash)?.scrollIntoView();
}
