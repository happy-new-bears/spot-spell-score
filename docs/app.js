"use strict";

const $ = (id) => document.getElementById(id);
const FAST = 2;          // playback rate between elements
const INTRO = 4;         // seconds of skating shown before the first element
const LEAD = 1.2;        // seconds of normal speed before an element starts
const TYPE = { jump: "Jump", spin: "Spin", sequence: "Step sequence" };
// Small glyphs for the coarse class: a take-off arc, a turn, a zigzag of steps.
const GLYPH = {
  jump: '<path d="M3 15C5 6 15 6 17 15"/><path d="M14.3 13.6 17 15l1-2.9"/>',
  spin: '<path d="M16 10a6 6 0 1 1-1.8-4.3"/><path d="M14.6 2.6 14.2 5.9l3.2.3"/>',
  sequence: '<path d="M2 13l4-6 4 6 4-6 4 6"/>',
};
const glyph = (t) => `<svg class="gl" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${GLYPH[t]}</svg>`;
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const fmt = (x) => x.toFixed(2);
const signed = (x) => (x < 0 ? "−" : "+") + Math.abs(x).toFixed(2);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/* ── Page chrome ── */
window.addEventListener("scroll", () => $("bar").classList.toggle("scrolled", scrollY > 8), { passive: true });
requestAnimationFrame(() => document.querySelector(".hero").classList.add("play"));

const tabs = [...document.querySelectorAll('[role="tab"]')];
function selectTab(tab) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  }
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => selectTab(t));
  t.addEventListener("keydown", (e) => {
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!d) return;
    const next = tabs[(i + d + tabs.length) % tabs.length];
    selectTab(next);
    next.focus();
  });
});

const zoom = $("zoom");
document.querySelectorAll("[data-zoom]").forEach((b) => b.addEventListener("click", () => {
  $("zoomImg").src = b.dataset.zoom;
  $("zoomImg").alt = b.querySelector("img").alt;
  zoom.showModal();
}));
$("zoomClose").addEventListener("click", () => zoom.close());
zoom.addEventListener("click", (e) => { if (e.target === zoom) zoom.close(); });

/* Fill the nav link of the section in view. */
const navLinks = [...document.querySelectorAll(".links a")];
const navTargets = navLinks.map((a) => document.querySelector(a.hash));
function spy() {
  const line = scrollY + innerHeight * 0.4;
  let k = -1;
  navTargets.forEach((s, i) => { if (s && s.offsetTop <= line) k = i; });
  navLinks.forEach((a, i) => a.classList.toggle("on", i === k));
  placeSlide(k);
}
const slide = document.querySelector(".links .slide");
let slideAt = -2;
function placeSlide(k, force) {
  if (k === slideAt && !force) return;
  slideAt = k;
  if (k < 0) { slide.classList.remove("on"); return; }
  const a = navLinks[k];
  // Coming out of hiding, appear in place; afterwards, slide between links.
  const jump = !slide.classList.contains("on");
  if (jump) slide.style.transition = "none";
  slide.style.width = a.offsetWidth + "px";
  slide.style.transform = `translateX(${a.offsetLeft}px)`;
  if (jump) { void slide.offsetWidth; slide.style.transition = ""; }
  slide.classList.add("on");
}
document.fonts.ready.then(() => placeSlide(slideAt, true));
addEventListener("scroll", spy, { passive: true });
addEventListener("resize", () => { spy(); placeSlide(slideAt, true); });
spy();

/* ── Title: each word acts out its verb ── */
const COLORS = { spot: "--spot", spell: "--spell", score: "--score" };
const SPELLS = [[["3Lz+3T", 81], ["3Lz+2T", 16], ["3Lz+4T", 3]], [["2A", 93], ["1A", 5], ["2F", 2]], [["3Lz+2T", 42], ["2Lz+3T", 42], ["3Lz+1T", 17]]];
const SCORES = ["+8.39", "+9.55", "+4.27", "+6.32"];
let spellN = 0, scoreN = 0;
function actOut(w) {
  if (w.dataset.busy) return;
  w.dataset.busy = "1";
  setTimeout(() => delete w.dataset.busy, 1300);
  const stage = w.dataset.stage;
  w.querySelectorAll(".chips, .float").forEach((n) => n.remove());
  w.classList.remove("sweep"); void w.offsetWidth; w.classList.add("sweep");
  if (stage === "spot") {
    w.querySelectorAll(".bk").forEach((b) => b.remove());
    for (const side of ["l", "r"]) {
      const b = document.createElement("span");
      b.className = "bk go " + side;
      b.setAttribute("aria-hidden", "true");
      w.appendChild(b);
      setTimeout(() => b.remove(), 1600);
    }
  } else if (stage === "spell") {
    const box = document.createElement("span");
    box.className = "chips";
    box.setAttribute("aria-hidden", "true");
    box.innerHTML = SPELLS[spellN++ % SPELLS.length].map(([n, p], k) => `<span class="chip${k ? "" : " top"}" style="--k:${k}">${n} ${p}%</span>`).join("");
    w.appendChild(box);
    setTimeout(() => box.remove(), 2200);
  } else {
    const f = document.createElement("span");
    f.className = "float";
    f.setAttribute("aria-hidden", "true");
    f.textContent = SCORES[scoreN++ % SCORES.length];
    w.appendChild(f);
    setTimeout(() => f.remove(), 1800);
  }
}
function bubbles(x, y, stage) {
  if (reduceMotion) return;
  const color = getComputedStyle(document.documentElement).getPropertyValue(COLORS[stage]);
  for (let i = 0; i < 12; i++) {
    const b = document.createElement("span");
    const a = (Math.PI * 2 * i) / 12 + Math.random() * 0.5;
    const r = 36 + Math.random() * 46;
    b.className = "bubble" + (i % 3 === 0 ? " ring" : "");
    b.style.cssText = `left:${x}px;top:${y}px;--c:${color};--s:${6 + Math.random() * 10}px;--dx:${Math.cos(a) * r}px;--dy:${Math.sin(a) * r - 18}px`;
    document.body.appendChild(b);
    setTimeout(() => b.remove(), 1000);
  }
}
document.querySelectorAll(".title .w").forEach((w) => {
  w.addEventListener("pointerenter", (e) => { if (e.pointerType === "mouse") actOut(w); });
  w.addEventListener("click", (e) => { bubbles(e.clientX, e.clientY, w.dataset.stage); delete w.dataset.busy; actOut(w); });
});

/* ── Method: selecting a card highlights its panel in the figure next to it ── */
function linkFigure(cards, fig, key) {
  let timer = 0;
  function focus(value) {
    clearTimeout(timer);
    for (const c of cards) c.setAttribute("aria-pressed", c.dataset[key] === value);
    fig.querySelectorAll(".region").forEach((r) => r.classList.toggle("on", r.dataset[key] === value));
    fig.classList.toggle("focus", Boolean(value));
    if (value) timer = setTimeout(() => focus(null), 6000);
  }
  for (const c of cards) {
    const pick = () => focus(c.getAttribute("aria-pressed") === "true" ? null : c.dataset[key]);
    c.addEventListener("click", pick);
    c.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
  }
  return focus;
}
const focusStage = linkFigure([...document.querySelectorAll(".step[data-stage]")], $("frameworkFig"), "stage");
linkFigure([...document.querySelectorAll(".part[data-part]")], $("namingFig"), "part");

const stageDots = [...document.querySelectorAll(".dots button")];
for (const d of stageDots) {
  d.addEventListener("click", () => {
    $("method").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
    focusStage(d.dataset.stage);
  });
}
let liveStage = null;
function setLive(stage) {
  if (stage === liveStage) return;
  liveStage = stage;
  for (const d of stageDots) d.classList.toggle("live", d.dataset.stage === stage);
}

/* ── Live demo ── */
const video = $("video");
const track = $("track");
const head = $("head");
const sheet = $("sheet");
let programs = [];
let P = null;               // current program
let committed = [];         // element committed to the sheet
let shown = -1;             // element whose Spell/Score cards are on display
let mode = "idle";          // idle | play | hold | paused
let userPaused = false;
let inView = false;
let lastT = 0;
let timers = [];
let segs = [];
let slots = [];

function clearTimers() { timers.forEach(clearTimeout); timers = []; }
function later(ms, fn) { timers.push(setTimeout(fn, reduceMotion ? Math.min(ms, 200) : ms)); }
function setIcon(btn, name, label) {
  btn.querySelector("use").setAttribute("href", "#i-" + name);
  btn.setAttribute("aria-label", label);
}

function waitHTML(text) { return `<p class="wait"><b aria-hidden="true"><i></i><i></i><i></i></b>${text}</p>`; }

function renderSpot(k, p) {
  const n = P.elements.length;
  const body = $("spotBody");
  const count = k < 0 ? `${committed.filter(Boolean).length} of ${n} found` : `Element ${k + 1} of ${n}`;
  if ($("spotCount").textContent !== count) $("spotCount").textContent = count;
  if (body.dataset.k !== String(k)) {
    body.dataset.k = k;
    if (k < 0) {
      body.innerHTML = waitHTML("Watching for the next element");
    } else {
      body.innerHTML = `<div class="kind pop"><strong>${TYPE[P.elements[k].type]}</strong><span class="bar-fill"><span></span></span></div>`;
    }
    $("cardSpot").classList.toggle("live", k >= 0);
  }
  if (k >= 0) body.querySelector(".bar-fill span").style.setProperty("--p", Math.max(0, Math.min(1, p)));
}
function resetSpotBody() { delete $("spotBody").dataset.k; }

function renderSpell(k, animate) {
  const card = $("cardSpell");
  if (k < 0) {
    $("spellBody").innerHTML = waitHTML("Waiting for a spotted interval");
    $("spellAside").textContent = "";
    card.classList.remove("live");
    return;
  }
  const e = P.elements[k];
  $("spellAside").textContent = TYPE[e.type];
  const rows = e.candidates.map((c, i) => `
    <div class="cand${i === 0 ? " top" : ""}" style="--k:${i}">
      <span class="nm">${esc(c.name)}</span>
      <span class="pb"><span style="--p:${c.prob}"></span></span>
      <span class="pc num">${Math.round(c.prob * 100)}%</span>
    </div>`).join("");
  const bv = e.weighted
    ? `Base value <b class="num">${fmt(e.bv)}</b>, weighted over the top three names.`
    : `Base value <b class="num">${fmt(e.bv)}</b> from the ISU table.`;
  $("spellBody").innerHTML = `<div class="cands${animate ? " go" : ""}">${rows}</div><p class="note">${bv}</p>`;
  card.classList.add("live");
}

function renderScore(k, animate) {
  const card = $("cardScore");
  if (k < 0) {
    $("scoreBody").innerHTML = waitHTML("Waiting for an exact name");
    card.classList.remove("live");
    return;
  }
  const e = P.elements[k];
  let i = 0;
  const term = (v, label, hit) => `<span class="term${hit ? " hit" : ""}" style="--k:${i++}"><b class="num">${v}</b><small>${label}</small></span>`;
  const op = (s) => `<span class="op" style="--k:${i++}">${s}</span>`;
  let eq = term(fmt(e.bv), "base value") + op("+") + term(signed(e.residual), "BV residual");
  if (e.factor !== 1) eq += op("×") + term(e.factor.toFixed(1), "second half");
  eq += op("+") + term(signed(e.goe_points), `GOE, grade ${signed(e.goe)}`, true);
  $("scoreBody").innerHTML = `<div class="eq${animate ? " go" : ""}">${eq}</div>
    <div class="result${animate ? " go" : ""}"><span class="big num">${fmt(e.score)}</span><span class="vs">element score</span></div>`;
  card.classList.add("live");
}

function buildProgram() {
  track.querySelectorAll(".seg").forEach((s) => s.remove());
  segs = P.elements.map((e, k) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "seg";
    b.style.left = (100 * e.start / P.duration) + "%";
    b.style.width = (100 * (e.end - e.start) / P.duration) + "%";
    b.setAttribute("aria-label", `Jump to element ${k + 1}, ${TYPE[e.type].toLowerCase()}`);
    b.innerHTML = '<span class="fill"></span>';
    b.addEventListener("click", (ev) => { if (ev.detail === 0) seek(Math.max(0, e.start - 0.8), true); });
    track.appendChild(b);
    return b;
  });
  sheet.innerHTML = "";
  slots = P.elements.map(() => {
    const d = document.createElement("div");
    d.className = "slot";
    sheet.appendChild(d);
    return d;
  });
  const total = document.createElement("div");
  total.className = "total";
  total.id = "total";
  total.innerHTML = '<span class="lbl">TES</span><span class="big num" id="tes">0.00</span>';
  sheet.appendChild(total);
}

function fillSlot(k, animate) {
  const e = P.elements[k];
  const s = slots[k];
  s.className = "slot filled" + (animate ? " drop" : "");
  s.innerHTML = `<span class="ty ${e.type}">${glyph(e.type)}${e.type === "sequence" ? "Sequence" : TYPE[e.type]}</span><span class="nm">${esc(e.name)}</span><span class="sc num">${fmt(e.score)}</span>`;
  segs[k].classList.add("done");
  if (animate && sheet.scrollWidth > sheet.clientWidth) sheet.scrollTo({ left: s.offsetLeft - 8, behavior: "smooth" });
}

function updateTotal(animate) {
  let ours = 0;
  committed.forEach((c, k) => { if (c) ours += P.elements[k].score; });
  // Element scores are rounded, so once all are in, show the program TES itself.
  $("tes").textContent = fmt(committed.every(Boolean) ? P.tes : ours);
  const t = $("total");
  if (animate) { t.classList.remove("bump"); void t.offsetWidth; t.classList.add("bump"); }
}

/* After the last element: the full sheet, our prediction beside the official one. */
function renderReport(animate) {
  const r = $("report");
  const done = P && committed.length && committed.every(Boolean);
  r.hidden = !done;
  if (!done) { r.innerHTML = ""; return; }
  const delta = (x) => `<td class="d num${Math.abs(x) < 0.5 ? " close" : ""}">${signed(x)}</td>`;
  const rows = P.elements.map((e, k) => `
    <tr style="--k:${k}">
      <td class="n">${k + 1}</td>
      <td class="l">${TYPE[e.type]}</td>
      <th scope="row">${esc(e.name)}${e.official_name !== e.name ? `<small>Official: ${esc(e.official_name)}</small>` : ""}</th>
      <td class="num">${fmt(e.effective_bv)}</td>
      <td class="num">${signed(e.goe_points)}</td>
      <td class="num ours">${fmt(e.score)}</td>
      <td class="num">${fmt(e.official_score)}</td>
      ${delta(e.score - e.official_score)}
    </tr>`).join("");
  r.innerHTML = `
    <div class="report-h">
      <h3>Score sheet <span>${esc(P.event)}, ${esc(P.category)}</span></h3>
      <button type="button" class="btn" id="nextProg">Next program</button>
    </div>
    <div class="table-scroll"><table class="results-table sheet-table${animate ? " go" : ""}">
      <thead><tr><th scope="col">#</th><th scope="col" class="l">Class</th><th scope="col" class="l">Exact name</th><th scope="col">Base value</th><th scope="col">GOE</th><th scope="col">Ours</th><th scope="col">Official</th><th scope="col">Δ</th></tr></thead>
      <tbody>${rows}</tbody>
      <tfoot><tr><td></td><td></td><th scope="row">TES</th><td></td><td></td><td class="num ours">${fmt(P.tes)}</td><td class="num">${fmt(P.official_tes)}</td>${delta(P.tes - P.official_tes)}</tr></tfoot>
    </table></div>`;
  $("nextProg").addEventListener("click", () => { userPaused = false; nextProgram(); });
  if (animate) r.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
}

function activeAt(t) { return P.elements.findIndex((e) => t >= e.start && t < e.end); }

/* Bring every card, the sheet and the timeline in line with time t, without animation. */
function syncTo(t) {
  clearTimers();
  setLive(null);
  $("hold").classList.remove("on");
  if (mode === "hold") { beatK = -1; mode = "paused"; }
  committed = P.elements.map((e) => e.end <= t);
  slots.forEach((s, k) => {
    if (committed[k]) fillSlot(k, false);
    else { s.className = "slot"; s.innerHTML = ""; segs[k].classList.remove("done"); }
  });
  updateTotal(false);
  renderReport(false);
  const k = activeAt(t);
  resetSpotBody();
  const last = committed.lastIndexOf(true);
  shown = k >= 0 ? -1 : last;
  renderSpot(k, k >= 0 ? (t - P.elements[k].start) / (P.elements[k].end - P.elements[k].start) : 0);
  renderSpell(shown, false);
  renderScore(shown, false);
  lastT = t;
}

function seek(t, play) {
  video.currentTime = t;
  syncTo(t);
  if (play) { userPaused = false; start(); }
}

function start() {
  if (mode === "hold") return;
  const p = video.play();
  mode = "play";
  $("bigPlay").hidden = true;
  setIcon($("toggle"), "pause", "Pause");
  if (p) p.catch(() => { mode = "idle"; $("bigPlay").hidden = false; setIcon($("toggle"), "play", "Play"); });
}

function stop(byUser) {
  if (byUser) userPaused = true;
  setLive(null);
  if (mode === "hold") finishBeat();
  video.pause();
  mode = byUser ? "paused" : "idle";
  setIcon($("toggle"), "play", "Play");
  $("speed").classList.remove("on");
}

/* The decision beat: the video holds while Spell, then Score, then the sheet update. */
let beatK = -1;
function beat(k) {
  mode = "hold";
  beatK = k;
  video.pause();
  $("speed").classList.remove("on");
  $("hold").textContent = "Judging this element";
  $("hold").classList.add("on");
  renderSpot(k, 1);
  shown = k;
  renderSpell(k, true);
  setLive("spell");
  $("scoreBody").innerHTML = waitHTML("Looking up the base value");
  later(1400, () => { renderScore(k, true); setLive("score"); });
  later(3000, () => { committed[k] = true; fillSlot(k, true); updateTotal(true); setLive(null); if (k === P.elements.length - 1) later(700, () => renderReport(true)); });
  later(3700, () => {
    $("hold").classList.remove("on");
    beatK = -1;
    mode = "play";
    if (!userPaused && inView) start();
    else mode = "idle";
  });
}
function finishBeat() {
  clearTimers();
  if (beatK >= 0 && !committed[beatK]) { committed[beatK] = true; fillSlot(beatK, false); updateTotal(false); renderScore(beatK, false); renderReport(false); }
  $("hold").classList.remove("on");
  beatK = -1;
  mode = "paused";
}

function tick() {
  requestAnimationFrame(tick);
  if (!P || mode === "hold" || drag) return;
  const t = video.currentTime;
  const d = video.duration || P.duration;
  head.style.left = (100 * t / d) + "%";
  if (video.paused || video.seeking) return;

  const k = activeAt(t);
  // Crossed the end of an element during playback: judge it.
  const crossed = P.elements.findIndex((e, j) => !committed[j] && e.end <= t && e.end > lastT - 0.6);
  lastT = t;
  if (crossed >= 0) { segs[crossed].style.setProperty("--p", 1); setPose("hold"); beat(crossed); return; }

  segs.forEach((s, j) => s.classList.toggle("now", j === k));
  setLive(k >= 0 ? "spot" : null);
  if (k >= 0) {
    const e = P.elements[k];
    const p = (t - e.start) / (e.end - e.start);
    segs[k].querySelector(".fill").style.setProperty("--p", p);
    if (shown !== -1) { shown = -1; renderSpell(-1); renderScore(-1); }
    renderSpot(k, p);
  } else {
    renderSpot(-1);
  }
  const next = P.elements.find((e) => e.start > t);
  const rate = k >= 0 || (next && next.start - t < LEAD) ? 1 : FAST;
  if (video.playbackRate !== rate) video.playbackRate = rate;
  $("speed").classList.toggle("on", rate > 1);
  setPose(k >= 0 ? P.elements[k].type : rate > 1 ? "fast" : "");
}

let pose = null;
function setPose(name) {
  if (name === pose) return;
  head.classList.remove("jump", "spin", "sequence", "fast", "hold");
  if (name) head.classList.add(name);
  pose = name;
}

function load(i) {
  clearTimers();
  beatK = -1;
  P = programs[i];
  document.querySelectorAll(".prog").forEach((b, j) => b.setAttribute("aria-pressed", j === i));
  video.pause();
  const t0 = Math.max(0, P.elements[0].start - INTRO);
  video.poster = P.poster;
  video.src = P.video + "#t=" + t0.toFixed(1);
  buildProgram();
  syncTo(t0);
  setPose("");
  mode = "idle";
  if (!userPaused && inView) start();
  else { setIcon($("toggle"), "play", "Play"); }
}
function nextProgram() {
  const i = programs.indexOf(P);
  load((i + 1) % programs.length);
}

function buildPicker() {
  const box = $("programs");
  programs.forEach((p, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "prog";
    b.setAttribute("aria-pressed", "false");
    b.innerHTML = `<img src="${p.poster}" alt="" width="112" height="63" loading="lazy"><span><span class="ev">${esc(p.event)}</span><br><span class="ct">${p.category}, short program</span></span>`;
    b.addEventListener("click", () => { userPaused = false; load(i); });
    box.appendChild(b);
  });
}

/* Timeline: press and drag to scrub; a press without a drag jumps to that point or element. */
let drag = null;
function timeAt(x) {
  const r = track.getBoundingClientRect();
  const d = video.duration || P.duration;
  return Math.max(0, Math.min(d - 0.1, (x - r.left) / r.width * d));
}
let scrubFrame = 0;
function scrub(t) {
  head.style.left = (100 * t / (video.duration || P.duration)) + "%";
  cancelAnimationFrame(scrubFrame);
  scrubFrame = requestAnimationFrame(() => {
    if (video.fastSeek) video.fastSeek(t); else video.currentTime = t;
    syncTo(t);
  });
}
track.addEventListener("pointerdown", (ev) => {
  if (ev.button !== 0 || !P) return;
  drag = { x: ev.clientX, moved: false, resume: mode === "play" || mode === "hold", seg: ev.target.closest(".seg") };
  track.setPointerCapture(ev.pointerId);
});
track.addEventListener("pointermove", (ev) => {
  if (!drag) return;
  if (!drag.moved) {
    if (Math.abs(ev.clientX - drag.x) < 4) return;
    drag.moved = true;
    if (mode === "hold") finishBeat();
    video.pause();
    mode = "paused";
    setPose("hold");
    track.classList.add("dragging");
  }
  scrub(timeAt(ev.clientX));
});
function endDrag(ev) {
  if (!drag) return;
  const d = drag;
  drag = null;
  track.classList.remove("dragging");
  if (d.moved) {
    const t = timeAt(ev.clientX);
    video.currentTime = t;
    syncTo(t);
    if (d.resume) { userPaused = false; start(); } else { setIcon($("toggle"), "play", "Play"); }
  } else if (ev.type === "pointerup") {
    const k = d.seg ? segs.indexOf(d.seg) : -1;
    seek(k >= 0 ? Math.max(0, P.elements[k].start - 0.8) : timeAt(ev.clientX), true);
  }
}
track.addEventListener("pointerup", endDrag);
track.addEventListener("pointercancel", endDrag);
$("toggle").addEventListener("click", () => (mode === "play" || mode === "hold" ? stop(true) : (userPaused = false, start())));
$("bigPlay").addEventListener("click", () => { userPaused = false; start(); });
video.addEventListener("click", () => (mode === "play" || mode === "hold" ? stop(true) : (userPaused = false, start())));
video.addEventListener("waiting", () => { if (mode === "play") { $("hold").textContent = "Loading video"; $("hold").classList.add("on"); } });
video.addEventListener("playing", () => { if (mode !== "hold") $("hold").classList.remove("on"); $("hold").textContent = "Judging this element"; });
// If playback stops without anyone asking (a stalled download, a browser hiccup), pick it up again.
setInterval(() => {
  if (mode === "play" && video.paused && !video.ended && !video.seeking && !drag && inView && !document.hidden) video.play().catch(() => {});
}, 1500);
// The program ends on its score sheet; the next one starts from the sheet's button or the picker.
video.addEventListener("ended", () => { if (mode !== "hold") stop(false); });

new IntersectionObserver((entries) => {
  inView = entries[0].isIntersecting;
  if (!P) return;
  if (inView && !userPaused && mode === "idle") start();
  else if (!inView && mode === "play") stop(false);
}, { threshold: 0.35 }).observe($("demo"));

fetch("assets/demo/programs.json")
  .then((r) => r.json())
  .then((data) => {
    programs = data;
    buildPicker();
    load(0);
    requestAnimationFrame(tick);
  })
  .catch(() => {
    $("spotBody").innerHTML = '<p class="wait">The demonstration data could not be loaded. Serve this folder over HTTP to view it.</p>';
  });
