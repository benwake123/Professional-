// The director of the live stage: takes what the program reports, moves the camera, writes the captions and plays each trade as it happens.
import { Stage, Camera, clamp, mix, mix3, ease, easeOut, smooth } from "./gl.js";
import { Mind, Landscape, Book, Effects, height, BLUE, ORANGE, GREEN, RED, WHITE, GREY } from "./scenes.js";
import { h, s, num, signed, usd, usdSigned, usdShort, pct, day } from "./charts.js";

const CALM = matchMedia("(prefers-reduced-motion: reduce)"), VIEWS = [["mind", "Model"], ["land", "Trade"], ["book", "Open trades"]], SYMS = ["SPY", "QQQ"], STEPS = ["Prices", "Readings", "Models", "Score", "Contract", "Similar days", "Size", "Order"];
const NY = { timeZone: "America/New_York" }, short = d => day(d, { month: "short", day: "numeric" }), plural = (n, w) => `${num(n)} ${w}${n === 1 ? "" : "s"}`, clock = iso => new Date(iso).toLocaleTimeString("en-US", { ...NY, hour: "numeric", minute: "2-digit" });
const verdict = v => v < .5 ? "sell a put spread" : v < .67 ? "buy a call" : v < .8 ? "buy calls, double size" : "buy calls, triple size", of = e => e === "calls" ? "the premium" : "the credit";
class Stopped extends Error {}

/** A ticket, or an open trade with its odds, in the one form the stage draws. */
export function deal(x) {
  const t = x.trade || x, n = Math.max(t.contracts, 1), odds = x.trade ? x.odds : x.odds, net = t.net ?? t.worst ?? t.mid, up = 100 * n * t.unit * t.target, down = 100 * n * t.unit * t.stop, k = t.legs, put = k.length > 1;
  return { key: (x.trade ? "t" : "k") + t.id, id: x.trade ? t.id : null, sym: t.sym, engine: t.engine, odds, score: t.score, contracts: n, net, up, down, last: t.last_day, opened: t.opened, name: `${t.sym} ${put ? `${k[0].strike}/${k[1].strike} put spread` : `${k[0].strike} ${k[0].right > 0 ? "call" : "put"}`}`, expiry: k[0].expiry, sessions: t.sessions,
    legs: k.map(l => ({ ...l, text: `${l.side > 0 ? "Buy" : "Sell"} ${l.strike} ${l.right > 0 ? "call" : "put"}` })), words: { target: `Take profit ${usdSigned(up)}`, stop: `Stop ${usdSigned(-down)}`, time: `Time limit: ${short(t.last_day)}` } };
}
const point = (t, x) => { const L = Math.max(x.sessions || t.sessions || 5, 1), T = t.target, S = t.stop, pts = [[0, 0]]; for (const [d, v] of (t.trail || []).map((q, i, a) => [i === a.length - 1 ? x.day : null, q[1], q[0]])) pts.push([d, height(v, T, S)]); const n = pts.length - 1; return pts.map(([d, y], i) => [clamp((i === 0 ? 0 : d ?? Math.max(x.day - (n - i), 0)) / L), y]); };

// ---------------------------------------------------------------- text that floats next to things
class Labels {
  constructor(root) { this.root = root; this.map = new Map(); }
  frame(list, stage, area) {
    const used = []; for (const l of this.map.values()) l.seen = false;
    for (const l of list.map(l => (l.rank = l.pri + (this.map.get(l.id)?.on ? 6 : 0), l)).sort((a, b) => b.rank - a.rank)) {
      let e = this.map.get(l.id); if (!e) { e = { el: h("div", {}), key: null, on: false }; this.root.append(e.el); this.map.set(l.id, e); } e.seen = true; const key = l.cls + "|" + l.text + "|" + (l.value ?? "");
      if (e.key !== key) { e.el.className = "lb " + l.cls + (e.on ? " on" : ""); e.el.replaceChildren(h("span", {}, l.text), ...(l.value != null && l.value !== "" ? [h("b", {}, l.value)] : [])); if (!l.fixed || e.key === null) e.w = 0; e.key = key; }
      if (!e.w) { e.w = e.el.offsetWidth; e.h = e.el.offsetHeight; } const [px, py, w] = stage.project(l.at), x = Math.round(px + (l.dx || 0) - (l.ax ?? .5) * e.w), y = Math.round(py + (l.dy || 0) - (l.ay ?? .5) * e.h);
      let ok = w > .2 && x > area.left - 14 && y > area.top - 34 && x + e.w < area.right + 14 && y + e.h < area.bottom + 6; if (ok && !l.solid) for (const u of used) if (x < u[2] + 6 && x + e.w > u[0] - 6 && y < u[3] + 2 && y + e.h > u[1] - 2) { ok = false; break; } if (ok) used.push([x, y, x + e.w, y + e.h]);
      if (ok || e.on) e.el.style.transform = `translate(${x}px, ${y}px)`; if (ok !== e.on) { e.on = ok; e.el.classList.toggle("on", ok); }
    }
    for (const [id, e] of this.map) if (!e.seen) { if (e.on) { e.on = false; e.el.classList.remove("on"); e.idle = 0; } else if ((e.idle = (e.idle || 0) + 1) > 60) { e.el.remove(); this.map.delete(id); } }
  }
}

// ---------------------------------------------------------------- the director
export class Live {
  constructor({ api, start = {} }) {
    this.api = api; this.sym = start.sym || "SPY"; this.mode = "live"; this.view = "mind"; this.alpha = { mind: 1, land: 0, book: 0 }; this.pose = null; this.drag = [0, 0]; this.timers = new Set(); this.queue = []; this.deals = new Map(); this.time = 0; this.shake = 0; this.rest = 0; this.inset = { top: 90, bottom: 110, left: 24, right: 24 }; this.etf = {}; this.fps = 60;
    this.build(); try { this.stage = new Stage(this.canvas); } catch (e) { this.dead = e.message; this.root.classList.add("dead"); this.lab.append(h("p", { class: "sorry" }, `${e.message} Everything else on this page works without it.`)); return; }
    this.cam = new Camera(); this.mind = new Mind(); this.land = new Landscape(); this.book = new Book(); this.fx = new Effects(); this.labels = new Labels(this.lab); this.apart(); this.hands();
  }

  build() {
    const seg = (label, items, pick) => { const box = h("div", { class: "seg", role: "group", "aria-label": label }, items.map(([k, t]) => h("button", { type: "button", "data-k": k, onclick: () => pick(k) }, t))); box.set = v => { for (const b of box.children) b.setAttribute("aria-pressed", String(b.dataset.k === v)); }; return box; };
    this.canvas = h("canvas", { "aria-hidden": "true" }); this.lab = h("div", { class: "labels", "aria-hidden": "true" }); this.tag = h("span", { class: "tag" }); this.head = h("h2", {}, "Starting"); this.sub = h("p", {}, "Loading prices and training the models. This takes about ten seconds the first time."); this.symSeg = seg("ETF", SYMS.map(x => [x, x]), k => this.pick(k)); this.viewSeg = seg("What to look at", VIEWS, k => { this.touch(); this.go(k); });
    this.showBtn = h("button", { class: "sb", type: "button", onclick: () => this.rehearse() }, "Show an entry"); this.tmBtn = h("button", { class: "sb", type: "button", onclick: () => this.mode === "machine" ? this.leaveMachine() : this.openMachine() }, "Time machine"); this.side = h("aside", { class: "tally", hidden: true }); this.slip = h("aside", { class: "slip", hidden: true }); this.tipEl = h("div", { class: "tip", hidden: true }); this.strip = h("ol", { class: "strip" }, STEPS.map((t, i) => h("li", {}, h("button", { type: "button", onclick: () => { this.touch(); this.go(i < 4 ? "mind" : i < 6 ? "land" : "book"); } }, h("small", {}, t), h("b", {}, "–"))))); this.next = h("div", { class: "next" }); this.reel = h("div", { class: "reel", hidden: true });
    this.root = h("section", { class: "stage", "aria-label": "The system at work" }, this.canvas, this.lab, h("header", { class: "hud" }, h("div", { class: "say" }, this.tag, this.head, this.sub), h("div", { class: "ctl" }, h("div", {}, this.symSeg, this.viewSeg), h("div", {}, this.showBtn, this.tmBtn))), this.side, this.slip, this.tipEl, h("div", { class: "deck" }, this.strip, this.next, this.reel)); this.symSeg.set(this.sym); this.viewSeg.set(this.view); this.badge();
  }

  /** The three scenes stand one behind the other, so that going to the next one means flying through the last. */
  apart() { this.mind.o = [0, 0, 0]; this.land.o = [0, 0, -46]; this.book.o = [0, 0, -96]; }

  // ------------------------------------------------------------ what the program reports

  feed(kind, d) {
    if (this.dead) return; if (kind === "mind") { this.etf = d.etf; this.asof = d.asof; if (this.mode === "live" && !this.playing) this.look(); this.facts(); if (!this.view0) { this.view0 = true; this.settle(); } }
    else if (kind === "plan") { this.plan = d.plan; for (const e of d.plan.entries) if (e.ticket?.odds?.grid) this.deals.set("k" + e.sym, deal(e.ticket)); this.stock(); this.facts(); }
    else if (kind === "stage") { if (!this.view0) { this.head.textContent = d.text; } }
    else if (kind === "decision") this.cue(w => this.decision(w));
    else if (kind === "entered") { this.book.hidden.add(String(d.trade.id)); if (d.ticket?.odds?.grid) { const k = deal({ trade: d.trade, odds: d.ticket.odds }); this.cue(w => this.entry(w, k, false)); } else this.cue(async () => { this.book.hidden.clear(); }); }
    else if (kind === "closed") this.cue(w => this.exit(w, d.trade));
    else if (kind === "sending" && d.account === "alpaca" && !this.playing) this.say(`Sending the ${d.ticket.sym} order to Alpaca`, "It starts at the middle of the market and gives way a little until it is filled.");
  }

  /** Keep the open trades in step with the program, unless one of them is just being played. */
  stock() { if (this.queue.length || this.playing || this.mode === "machine" || !this.plan) return; this.book.hidden.clear(); this.book.sync(this.plan.exits.map(x => this.chip(x))); }
  chip(x) { const t = x.trade; return { id: t.id, sym: t.sym, engine: t.engine, pts: point(t, x), info: { name: deal({ trade: t }).name, value: x.pnl == null ? "" : usdSigned(x.pnl) } }; }

  look() { const v = this.etf[this.sym]; if (v) this.mind.set(v); if (this.view !== "land" || !this.land.trade || this.land.trade.sym !== this.sym) this.words(); }

  // ------------------------------------------------------------ scripts: things that take time

  cue(fn) { this.queue.push(fn); if (this.queue.length > 6) this.queue.splice(0, this.queue.length - 6); if (this.mode !== "live" || !this.playing) this.turn(true); }
  turn(cut) { if (this.queue.length) { if (this.mode === "machine") this.leaveMachine(true); this.mode = "live"; this.badge(); this.script(this.queue.shift(), true); } else if (!cut) { this.playing = false; this.stock(); this.settle(); } }
  script(fn, playing = false) {
    if (this.cur) this.cur.dead = true; const me = this.cur = { dead: false }; this.playing = playing; this.showBtn.textContent = playing ? "Skip" : "Show an entry";
    const wait = (sec, each) => new Promise((ok, no) => { if (me.dead) return no(new Stopped()); if (CALM.matches && each) { each(1); sec = .05; } this.timers.add({ me, t: 0, sec, each, ok, no }); });
    fn(wait).catch(e => { if (!(e instanceof Stopped)) console.error(e); }).finally(() => { if (this.cur === me) { this.cur = null; if (playing) this.turn(); } });
  }
  tick(dt) { for (const t of [...this.timers]) { if (t.me.dead) { this.timers.delete(t); t.no(new Stopped()); continue; } t.t += dt; t.each?.(clamp(t.t / t.sec)); if (t.t >= t.sec) { this.timers.delete(t); t.ok(); } } }

  /** After a show or a click: everything complete, then the quiet tour from one view to the next. */
  settle() { this.clean(); this.look(); this.words(); this.showBtn.textContent = "Show an entry"; this.script(w => this.tour(w)); }
  clean() { Object.assign(this.mind.show, { inputs: 1, votes: 1, score: 1 }); this.land.rise = this.land.box = 1; this.land.slam = this.land.slam.map(() => 9); this.slip.hidden = true; this.slip.className = "slip"; this.fx.orb = null; if (this.stage) this.stage.flash = [1, 1, 1, 0]; this.mark(-1); }
  touch() { this.rest = 45; if (this.playing) { this.queue.length = 0; if (this.cur) this.cur.dead = true; this.cur = null; this.playing = false; this.clean(); this.stock(); this.showBtn.textContent = "Show an entry"; } if (this.mode === "machine") this.leaveMachine(true); this.mode = "live"; this.badge(); }

  async tour(w) {
    for (;;) {
      if (this.view === "land") await this.replayLand(w); else await w(this.view === "mind" ? 13 : 9); while (this.rest > 0 || CALM.matches || this.pressed) await w(1);
      const i = VIEWS.findIndex(v => v[0] === this.view); let to = VIEWS[(i + 1) % 3][0]; if (to === "land" && !(await this.bring(this.sym))) to = "book"; if (to === "book" && !this.book.item.size) to = "mind"; if (to === "mind") this.pick(SYMS[(SYMS.indexOf(this.sym) + 1) % 2], true); if (to !== this.view) await this.fly(w, to, 2.2); this.words();
    }
  }
  async go(view) {
    this.script(async w => { if (view === "land" && !(await this.bring(this.sym))) { this.say(`No ${this.sym} trade to show yet`, "It appears here as soon as there is one."); return; } if (view !== this.view) await this.fly(w, view, 1.5); this.words(); await this.tour(w); });
  }
  pick(sym, quiet) { if (!quiet) this.touch(); this.sym = sym; this.symSeg.set(sym); this.look(); this.facts(); if (!quiet) this.go(this.view); if (this.tm) this.tm.shown = -1; }

  /** Get the full picture of the ETF's current ticket, or of its newest open trade. */
  async bring(sym, fresh) {
    const e = this.plan?.entries.find(x => x.sym === sym); let d = e?.action === "ENTER" || e?.blind ? this.deals.get("k" + sym) : null;
    if (!d) { const x = [...(this.plan?.exits || [])].filter(x => x.trade.sym === sym).sort((a, b) => b.trade.id - a.trade.id)[0]; if (!x) return null; const key = "t" + x.trade.id, old = this.deals.get(key); if (old && old.asof === this.plan.asof) d = old; else try { d = deal(await this.api("outlook/" + x.trade.id)); d.asof = this.plan.asof; this.deals.set(key, d); } catch { d = old; } }
    if (d && (fresh || this.land.trade !== d)) { this.land.set(d); this.land.clock = 0; this.land.slam = d.legs.map(() => 9); } return d;
  }
  async replayLand(w) { const L = this.land; L.clock = 0; await w(1.2); await w(L.H > 7 ? 7 : 5.5, t => { L.clock = t * (L.H + .6); }); L.clock = L.H + .6; await w(8); }

  // ------------------------------------------------------------ the camera

  aim(view) {
    const c = this.cam, W = this.stage.W, H = this.stage.H, i = this.goal(view), o = this[view].o, wide = W > 720; if (this.tm) { const m = this.mind, b = this.book, a = m.o[0] - m.size[0] / 2, z = b.o[0] + b.size[0] / 2 + 1.1, stack = b.o[0] === m.o[0]; return { at: stack ? [0, b.o[1] / 2, -1] : [(a + z) / 2, 0, -.6], dist: c.fit(stack ? Math.max(b.size[0], m.size[0]) : z - a, stack ? 19 : 9.4, W, H, i) * 1.02, yaw: stack ? 0 : .10, pitch: .10 }; }
    if (view === "mind") { this.mind.shape((W - i.left - i.right) / (H - i.top - i.bottom)); return { at: [o[0], o[1] + .05, o[2] + .7], dist: c.fit(...this.mind.size, W, H, i), yaw: .05, pitch: .05 }; }
    if (view === "land") { const calls = this.land.trade?.engine === "calls"; return { at: [o[0] + (wide ? .3 : 0), o[1] - .1, o[2] - 3.2], dist: c.fit(wide ? 13.4 : 12.2, 7.2, W, H, i) * 1.04, yaw: calls ? .46 : -.44, pitch: .27 }; }
    return { at: [o[0], o[1], o[2] - 2.6], dist: c.fit(this.book.size[0] + .4, 6.2, W, H, i), yaw: -.13, pitch: .22 };
  }
  goal(view) { const W = this.stage?.W || 1200, wide = W > 900, deck = this.reel.hidden ? this.deckH || 84 : this.reel.offsetHeight + 16; return { top: Math.max(this.hudH || 96, 84) + (view === "book" && wide ? 0 : 6), bottom: deck + (wide || view !== "land" ? 14 : 130), left: 20, right: view === "land" && wide ? (this.slip.hidden ? 236 : 330) : 20 }; }

  /** Fly from what is on screen to another view; the old one fades as the camera passes through it. */
  async fly(w, to, sec) {
    const from = this.view, a = { ...this.pose }, alpha = { ...this.alpha }; this.view = to; this.viewSeg.set(to); this.side.hidden = to !== "land"; this.rebase = true; this.flight = { a, k: 0 }; if (to !== from) this.drag = [0, 0];
    await w(sec, t => { this.flight = { a, k: ease(t) }; for (const v of ["mind", "land", "book"]) this.alpha[v] = v === to ? mix(alpha[v], 1, smooth(.30, .85, t)) : mix(alpha[v], 0, smooth(.25, .72, t)); }).finally(() => { this.flight = null; for (const v of ["mind", "land", "book"]) this.alpha[v] = +(v === to); });
  }

  camera(dt) {
    const g = this.goal(this.view), k = 1 - Math.exp(-dt * 5); for (const q of Object.keys(g)) this.inset[q] += (g[q] - this.inset[q]) * k; let p = this.aim(this.view);
    if (this.flight) { const { a, k: f } = this.flight; p = { at: mix3(a.at, p.at, f), dist: mix(a.dist, p.dist, f) + Math.sin(f * Math.PI) * 1.5, yaw: mix(a.yaw, p.yaw, f), pitch: mix(a.pitch, p.pitch, f) }; } else if (this.pose) { const f = 1 - Math.exp(-dt * 4); p = { at: mix3(this.pose.at, p.at, f), dist: mix(this.pose.dist, p.dist, f), yaw: mix(this.pose.yaw, p.yaw, f), pitch: mix(this.pose.pitch, p.pitch, f) }; } this.pose = p;
    if (!this.pressed && this.rest <= 0) this.drag = this.drag.map(x => x * Math.exp(-dt * .8)); const t = CALM.matches ? 0 : this.time, sway = this.view === "mind" ? .09 : .13, yaw = p.yaw + this.drag[0] + Math.sin(t * .17) * sway, pitch = clamp(p.pitch + this.drag[1] + Math.sin(t * .23) * .03, -.5, 1.35), j = this.shake = this.shake * Math.exp(-dt * 7), c = this.cam;
    const at = [p.at[0] + (Math.random() - .5) * j, p.at[1] + (Math.random() - .5) * j, p.at[2]]; c.at = at; c.eye = [at[0] + p.dist * Math.sin(yaw) * Math.cos(pitch), at[1] + p.dist * Math.sin(pitch), at[2] + p.dist * Math.cos(yaw) * Math.cos(pitch)];
  }

  // ------------------------------------------------------------ words on the stage

  badge(text) { const m = this.mode; this.tag.className = "tag " + (text ? "test" : m === "machine" ? "test" : "on"); this.tag.textContent = text || (m === "machine" ? "Backtest" : "Live"); this.tmBtn.textContent = m === "machine" ? "Back to live" : "Time machine"; }
  say(title, sub = "") { if (this.head.textContent !== title) this.head.textContent = title; if (this.sub.textContent !== sub) this.sub.textContent = sub; }
  words() {
    if (this.playing || this.mode === "machine" || this.dead) return; const v = this.etf[this.sym]; if (!v) return;
    if (this.view === "mind") { const top = [...v.why].sort((a, b) => Math.abs(b.push) - Math.abs(a.push)), pull = k => top.filter(w => Math.sign(w.push) === k).slice(0, 2).map(w => w.label.toLowerCase().replace(/\b(vix|rsi|skew)\b/g, x => x.toUpperCase())).join(" and "); this.say(`${this.sym} scores ${v.score.toFixed(2)}: ${verdict(v.score)}`, `43 readings feed five models. Strongest pull towards calls: ${pull(1)}. Towards put spreads: ${pull(-1)}.`); }
    else if (this.view === "land") { const d = this.land.trade; if (d) this.say(d.name, `The box is the trade. It leaves through the ceiling (take profit), the floor (stop) or the far wall (time limit). Each trail is this same trade after one of the past days most like today.`); }
    else { const p = this.plan, n = p?.exits.length || 0, sum = p ? p.exits.reduce((a, x) => a + (x.pnl || 0), 0) : 0; this.say(n ? `${plural(n, "open trade")}, ${usdSigned(sum)} so far` : "No open trades", n ? "Every trade sits in the same box: take profit at the ceiling, stop at the floor, time limit at the far wall. Checked once a day at the close." : ""); }
  }

  /** The strip along the bottom: every step of the decision with today's number in it. */
  facts() {
    const v = this.etf[this.sym], p = this.plan; if (!v) return; const e = p?.entries.find(x => x.sym === this.sym), mine = p?.exits.filter(x => x.trade.sym === this.sym && x.today)[0], k = e?.ticket, t = k || mine?.trade, o = k?.odds || mine?.trade.odds, votes = v.votes.map(x => x.value), last = p?.exits.length || 0;
    const txt = [`${num(v.close, 2)} ${signed(100 * v.change, 1, "%")}`, `VIX ${num(v.vix, 1)}`, `${Math.min(...votes).toFixed(2)} to ${Math.max(...votes).toFixed(2)}`, v.score.toFixed(2), t ? deal(t).name.replace(this.sym + " ", "") : "None", o ? `${pct(o.p_win)} made money` : "–", t ? plural(Math.max(t.contracts, 0), "contract") : "–", e?.action === "DONE" ? "Open" : e?.action === "ENTER" ? (p.phase === "closed" ? "Ready" : `At ${clock(p.next_decision)}`) : e?.action === "SENDING" ? "Being filled" : "None today"];
    [...this.strip.querySelectorAll("b")].forEach((b, i) => { b.textContent = txt[i]; });
  }
  /** Which step is running. `busy`: its number is still being worked out, so it stays hidden. */
  mark(i, busy) { [...this.strip.children].forEach((x, k) => { x.className = i < 0 ? "" : k < i ? "done" : k === i ? "now" + (busy ? " busy" : "") : "todo"; }); }
  countdown() {
    const p = this.plan; if (!p) return; const left = Math.max(0, (new Date(p.next_decision) - Date.now()) / 1000), d = Math.floor(left / 86400), hh = Math.floor(left % 86400 / 3600), mm = Math.floor(left % 3600 / 60), ss = Math.floor(left % 60), two = x => String(x).padStart(2, "0"), when = new Date(p.next_decision).toLocaleDateString("en-US", { ...NY, weekday: "short" });
    const a = p.auto ? "Next decision" : "Next decision (automatic trading is off)", b = left <= 0 ? "Now" : (d ? `${d}d ` : "") + `${two(hh)}:${two(mm)}:${two(ss)}`, c = `${when} ${clock(p.next_decision)} New York`, key = a + b + c; if (key === this.lastCount) return; this.lastCount = key; if (!this.next.firstChild) this.next.append(h("small"), h("b"), h("span")); [a, b, c].forEach((x, i) => { this.next.children[i].textContent = x; });
  }

  tally(final) {
    const L = this.land, d = L.trade; if (!d || this.side.hidden) return; const o = d.odds, n = L.tally(), all = L.path.length, sum = n[0] + n[1] + n[2], end = sum >= all || L.clock > L.H, share = end ? [o.p_target, o.p_stop, o.p_time] : n.map(x => x / all), key = end + share.join() + d.key + sum; if (key === this.tallyKey) return; this.tallyKey = key;
    if (!this.side.firstChild) this.side.append(h("h3"), ...["Took profit", "Hit the stop", "Ran out of time"].map((t, i) => h("div", { class: "row r" + i }, h("span", {}, t), h("b"), h("i", {}, h("u")))), h("p"));
    const c = this.side.children; c[0].textContent = end ? `After ${num(o.days)} similar days` : `${num(Math.round(sum / all * o.days))} of ${num(o.days)} replays done`; share.forEach((x, i) => { c[i + 1].children[1].textContent = pct(x); c[i + 1].querySelector("u").style.width = 100 * x + "%"; }); c[4].textContent = end ? `Made money ${pct(o.p_win)} of the time. Average result ${signed(100 * o.expected, 0, "%")} of ${of(d.engine)}.` : `Days since ${o.since.slice(0, 4)} that looked most like this one`;
  }

  // ------------------------------------------------------------ the shows

  async decision(w) { this.clean(); this.say("Time to decide", "Fresh prices for SPY and QQQ, then the model, then the trades."); this.mark(0); if (this.view !== "mind") await this.fly(w, "mind", 1.6); this.fx.ring(this.mind.o, WHITE, 9, 1.4, false); await w(3); }

  /** One entry from start to finish. The same show plays for a real entry and for a rehearsal. */
  async entry(w, d, rehearsal) {
    this.clean(); this.playing = true; this.sym = d.sym; this.symSeg.set(d.sym); this.badge(rehearsal ? "Rehearsal, no order is sent" : ""); const v = this.etf[d.sym], M = this.mind, L = this.land, calls = d.engine === "calls", C = calls ? BLUE : ORANGE, st = this.stage; this.facts();
    if (v) {
      Object.assign(M.show, { inputs: 0, votes: 0, score: 0 }); M.set(v, true); this.mark(0); this.say(`${d.sym} at ${num(v.close, 2)}`, `${signed(100 * v.change, 1, "%")} on the day. VIX, the market's fear gauge, is at ${num(v.vix, 1)}.`); if (this.view !== "mind") await this.fly(w, "mind", 1.5); await w(1.3);
      this.mark(1); this.say("43 readings come in", "The longer a bar, the more unusual the reading. Blue pulls towards buying calls, orange towards selling put spreads."); await w(3.0, t => { M.show.inputs = t; }); await w(.5);
      this.mark(2, true); this.say("Five models vote", `Each learned from every trading day between 1990 and ${v.models.year - 1}, and each weighs the readings in its own way.`); await w(2.6, t => { M.show.votes = t; });
      this.mark(3, true); await w(1.1, t => { M.show.score = t; }); this.mark(3); this.say(`Score ${v.score.toFixed(2)}: ${verdict(v.score)}`, calls ? "Above 0.50 the system buys a call. Above 0.67 it doubles the size, above 0.80 it triples it." : "Below 0.50 it stays out of calls and sells a small, far-away put spread instead."); this.fx.ring([M.o[0], M.o[1] + .1, M.o[2] + 2.2], C, 6, 1.3, false); await w(2.3);
    }
    L.set(d); L.clock = 0; L.box = L.rise = 0; L.slam = d.legs.map(() => 0); this.tallyKey = null; this.mark(4); this.say(d.name, calls ? `A call that gains when ${d.sym} rises. It expires ${short(d.expiry)}, but is held for at most ${plural(d.sessions, "trading day")}.` : `It keeps the credit if ${d.sym} stays above ${d.legs[0].strike} until ${short(d.expiry)}. The lower put caps the loss.`);
    await this.fly(w, "land", 1.7); await w(1.3, t => { L.box = ease(t * 1.6); L.rise = ease(t); });
    for (let i = 0; i < d.legs.length; i++) { await w(.42, t => { L.slam[i] = t; }); this.shake = .32; const x = L.o[0] + L.X(d.legs[i].strike); this.fx.ring([x, L.o[1] - 1.8, L.o[2]], C, 2.6, .8); this.fx.burst([x, L.o[1] - 1.8, L.o[2] - .3], C, 34, 3); await w(.55, t => { L.slam[i] = 1 + t; }); L.slam[i] = 9; }
    this.mark(5, true); this.say("The same trade after 1,000 similar days", `Every trail starts from today's price and today's quotes, then follows what the market did after a day that looked like this one.`); await w(L.H > 7 ? 7 : 5.6, t => { L.clock = t * (L.H + .6); }); L.clock = L.H + .6; this.mark(5); await w(2.2);
    this.mark(6); this.print(d, rehearsal); this.say(`Size: ${plural(d.contracts, "contract")}`, calls ? `Small enough that a stop costs about ${usd(d.down)}, big enough to matter when it works.` : `A stop costs about ${usd(d.down)}. The size follows the account and the risk level.`); await w(2.4);
    this.mark(7); this.slip.classList.add("stamped"); const at = [L.o[0], L.o[1] + L.start[1], L.o[2]]; await w(.24); this.shake = .55; st.flash = [...C, 0]; this.fx.ring(at, C, 9, 1.5); this.fx.ring(at, WHITE, 5, 1.0); this.fx.burst(at, C, 150, 8); this.fx.burst(at, WHITE, 60, 5); this.say(rehearsal ? "In a real entry, this is where it is filled" : `Trade entered: ${d.contracts} × ${d.name}`, `It closes at ${usdSigned(d.up)}, at ${usdSigned(-d.down)}, or on ${short(d.last)}, whichever comes first.`); await w(1.7, t => { st.flash[3] = .55 * (1 - t) ** 3; }); st.flash[3] = 0;
    // the trade becomes an orb and takes its place among the others
    const id = d.id ?? "show", B = this.book, item = { id, sym: d.sym, engine: d.engine, pts: [[0, 0]], info: { name: d.name, value: "" } }; if (this.plan) B.sync([...this.plan.exits.filter(x => String(x.trade.id) !== String(id)).map(x => this.chip(x)), item]); B.hidden.add(String(id)); const end = B.spot(id), mid = [end[0] * .3, 3.4, (at[2] + end[2]) / 2]; this.fx.orb = { p: at.slice(), c: C, size: 22, tail: [] }; this.slip.classList.add("gone");
    const flight = this.fly(w, "book", 2.3), path = w(2.3, t => { const k = ease(t), u = 1 - k; this.fx.orb.p = [0, 1, 2].map(i => u * u * at[i] + 2 * u * k * mid[i] + k * k * end[i]); }); await Promise.all([flight, path]); this.fx.orb = null; B.hidden.delete(String(id)); const q = B.item.get(String(id)); if (q) q.age = 0; this.fx.ring(end, C, 2.4, 1.0); this.fx.burst(end, C, 40, 3); this.slip.hidden = true;
    this.say(rehearsal ? "Then it joins the open trades" : "Now it is watched every day at the close", "It leaves at the ceiling, at the floor, or at the far wall. Nobody has to click anything."); await w(4.2); if (rehearsal) { B.sync((this.plan?.exits || []).map(x => this.chip(x))); this.badge(); }
  }

  async exit(w, t) {
    this.clean(); const out = t.share >= t.target ? 1 : t.share <= -t.stop ? -1 : 0, C = out > 0 ? GREEN : out < 0 ? RED : WHITE, name = deal({ trade: t }).name; if (this.view !== "book") await this.fly(w, "book", 1.6); this.say(`Closing ${name}`, t.reason || ""); await w(.9); const at = this.book.spot(t.id); this.book.leave(t.id, out, [clamp((t.trail?.length || 1) / Math.max(t.sessions || 5, 1)), height(t.share, t.target, t.stop)]); await w(.45);
    if (at) { const p = [at[0], this.book.o[1] + (out ? out * 1.8 : at[1] - this.book.o[1]), out ? at[2] : this.book.o[2] - 6.4]; this.fx.burst(p, C, 90, 5); this.fx.ring(p, C, 3.2, 1.1, !!out); } this.say(`${out > 0 ? "Took profit" : out < 0 ? "Stopped out" : "Time is up"}: ${usdSigned(t.pnl)}`, `${name}. ${t.reason || ""}`); await w(3.2);
  }

  async rehearse() { if (this.playing) { if (this.cur) this.cur.dead = true; this.cur = null; this.playing = false; this.badge(); this.turn(); return; } this.touch(); const d = await this.bring(this.sym, true) || await this.bring(SYMS.find(x => x !== this.sym), true); if (!d) return this.say("No trade to rehearse yet", "Once a first ticket or trade exists, this button plays its entry."); this.script(w => this.entry(w, d, true), true); }

  /** The order slip that is printed and stamped. */
  print(d, rehearsal) {
    const pay = d.net > 0, row = (a, b) => h("div", {}, h("span", {}, a), h("b", {}, b)); this.slip.replaceChildren(h("header", {}, h("b", {}, d.sym), h("span", {}, d.engine === "calls" ? "Buy to open" : "Sell to open")), ...d.legs.map(l => h("div", { class: "leg" }, h("b", {}, `${l.side > 0 ? "Buy" : "Sell"} ${d.contracts * l.qty}`), h("span", {}, `${short(l.expiry)} $${l.strike} ${l.right > 0 ? "call" : "put"}`))), row(pay ? "Pay" : "Receive", `$${num(Math.abs(d.net), 2)}  (${usd(Math.abs(100 * d.contracts * d.net))})`), row("Take profit", usdSigned(d.up)), row("Stop", usdSigned(-d.down)), row("Out by", short(d.last)), h("em", {}, rehearsal ? "Rehearsal" : "Filled")); this.slip.className = "slip " + d.engine; this.slip.hidden = false; this.side.hidden = true;
  }

  // ------------------------------------------------------------ the time machine

  async openMachine(year) {
    if (this.playing) this.queue.length = 0; if (this.cur) this.cur.dead = true; this.cur = null; this.playing = false; this.clean(); this.mode = "machine"; this.badge(); year ||= this.year || 2024; this.year = year; this.say(`Loading ${year}`, ""); let R;
    try { R = await this.api("replay/" + year); } catch (e) { this.mode = "live"; this.badge(); this.say("The time machine is not ready", e.message); return this.settle(); } if (this.mode !== "machine" || this.year !== year) return;
    const first = !this.tm; if (first) this.back = this.view; const names = R.etf.SPY.keys.map((k, i) => ({ key: k, label: R.etf.SPY.labels[i], group: R.etf.SPY.groups[i], text: "" })), idx = R.etf.SPY.price; this.tm = { R, names, at: 0, shown: -1, on: !CALM.matches, speed: this.tm?.speed || 1, hold: idx.map(p => 1e5 * p / idx[0]), left: new Set() }; this.mind.fast = true; this.book.clear(); this.book.hidden.clear(); this.reel.hidden = false; this.strip.hidden = this.next.hidden = true; this.root.classList.add("machine"); this.side.hidden = true; this.film(); this.place(); if (first) { this.alpha = { mind: 1, land: 0, book: 1 }; this.pose = null; } this.viewSeg.set("");
  }
  place() { const m = this.mind, b = this.book, W = this.stage.W, i = this.goal("mind"), a = (W - i.left - i.right) / Math.max(this.stage.H - i.top - i.bottom, 100); if (a > 1.25) { m.shape(1.95); b.o = [m.size[0] / 2 + b.size[0] / 2 - .3, -.2, 0]; } else { m.shape(1.5); b.o = [0, -8.6, 0]; } }
  leaveMachine(quiet) { if (!this.tm) { this.mode = "live"; return; } this.tm = null; this.mode = "live"; this.mind.fast = false; this.root.classList.remove("machine"); this.reel.hidden = true; this.strip.hidden = this.next.hidden = false; this.book.clear(); this.apart(); this.view = "mind"; this.viewSeg.set("mind"); this.alpha = { mind: 1, land: 0, book: 0 }; this.pose = null; this.badge(); this.stock(); if (!quiet) this.settle(); }

  /** The strip of the year: account line, buy and hold for comparison, and the controls. */
  film() {
    const { tm } = this, R = tm.R, n = R.days.length, eq = R.equity, W = 1000, H = 100, all = [...eq, ...tm.hold], lo = Math.min(...all) * .97, hi = Math.max(...all) * 1.03, X = i => W * i / (n - 1), Y = v => H * (1 - (v - lo) / (hi - lo)), line = v => v.map((x, i) => (i ? "L" : "M") + X(i).toFixed(1) + " " + Y(x).toFixed(1)).join(""); const clip = s("rect", { x: 0, y: -5, width: 0, height: H + 10 }), months = []; R.days.forEach((d, i) => { const m = d.slice(5, 7); if (i && m !== R.days[i - 1].slice(5, 7)) months.push([i, day(d, { month: "short" })]); });
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", "aria-hidden": "true" }, s("defs", {}, s("clipPath", { id: "film" }, clip)), s("line", { x1: 0, x2: W, y1: Y(1e5), y2: Y(1e5), class: "base" }), s("path", { d: line(tm.hold), class: "hold faint" }), s("path", { d: line(eq), class: "eq faint" }), s("g", { "clip-path": "url(#film)" }, s("path", { d: line(tm.hold), class: "hold" }), s("path", { d: line(eq), class: "eq" }))), dot = h("i", { class: "head" }), bar = h("input", { type: "range", min: 0, max: n - 1, step: 1, value: 0, "aria-label": "Day of the year", oninput: e => { tm.at = +e.target.value; tm.jump = true; } });
    const years = h("select", { "aria-label": "Year", onchange: e => this.openMachine(+e.target.value) }, Array.from({ length: 29 }, (_, i) => 2026 - i).map(y => h("option", { value: y, selected: y === R.year }, String(y)))), play = h("button", { class: "sb", type: "button", onclick: () => { if (tm.at >= n - 1) { tm.at = 0; tm.jump = true; tm.on = true; } else tm.on = !tm.on; play.textContent = tm.on ? "Pause" : "Play"; } }, tm.on ? "Pause" : "Play"), rate = h("button", { class: "sb", type: "button", title: "Speed", onclick: () => { tm.speed = { 1: 2, 2: 4, 4: .5, .5: 1 }[tm.speed]; rate.textContent = tm.speed + "×"; } }, tm.speed + "×"), read = h("div", { class: "meter" }, h("b"), h("span"), h("small"));
    this.reel.replaceChildren(h("div", { class: "knobs" }, years, play, rate), h("div", { class: "film" }, h("div", { class: "track" }, svg, dot, bar), h("div", { class: "months" }, months.map(([i, m]) => { const e = h("span", {}, m); e.style.left = 100 * i / (n - 1) + "%"; return e; }))), read); Object.assign(tm, { clip, dot, bar, read, play, X, Y, n });
  }

  /** One day of the replay: what the filter saw and which trades were on. */
  turnTo(i) {
    const { tm } = this, R = tm.R, e = R.etf[this.sym], back = i < tm.shown || tm.jump || i > tm.shown + 3; tm.shown = i; tm.jump = false; if (e.score[i] != null) this.mind.set({ sym: this.sym, score: e.score[i], engine: e.score[i] >= .5 ? "calls" : "spreads", votes: R.models.map((name, j) => ({ name, value: e.votes[i][j] })), why: tm.names.map((w, j) => ({ ...w, odd: e.odd[i][j], push: e.push[i][j] })) });
    const now = [], T = this.book; R.trades.forEach((t, id) => { const [a, b, q, k, n, pnl, path, len] = t; if (a > i || b < i) return; const eng = k ? "spreads" : "calls", tg = k ? .9 : .5, sl = k ? 2 : .6, L = Math.max(len, b - a, 1), pts = [[0, 0], ...path.slice(0, i - a).map((v, j) => [(j + 1) / L, height(v, tg, sl)])]; if (b === i) { if (!back && T.item.has(String(id)) && !tm.left.has(id)) { const v = path.at(-1), out = v >= tg - .004 ? 1 : v <= -sl + .004 ? -1 : 0, C = out > 0 ? GREEN : out < 0 ? RED : GREY; T.leave(id, out, pts.at(-1)); const p = T.spot(id); if (p) this.fx.burst([p[0], T.o[1] + (out ? out * 1.8 : p[1] - T.o[1]), p[2]], C, 26, 3.4); } return; } now.push({ id, sym: q ? "QQQ" : "SPY", engine: eng, pts, info: null }); }); T.sync(now, back);
    const eq = R.equity[i], g = eq / 1e5 - 1, done = R.trades.filter(t => t[1] <= i), won = done.filter(t => t[5] > 0).length; this.say(day(R.days[i], { weekday: "short", month: "short", day: "numeric", year: "numeric" }), `${this.sym} score ${e.score[i] == null ? "–" : e.score[i].toFixed(2)}. ${plural(now.length, "open trade")}, ${plural(done.length, "trade")} finished${done.length ? `, ${pct(won / done.length)} of them with a profit` : ""}.`);
    const [b, sp, sm] = tm.read.children; b.textContent = usd(eq); sp.textContent = `${signed(100 * g, 0, "%")} this year`; sp.className = g >= 0 ? "up" : "down"; sm.textContent = `S&P 500 ${signed(tm.hold[i] / 1e3 - 100, 0, "%")}`; tm.bar.value = i; tm.bar.setAttribute("aria-valuetext", `${R.days[i]}, account ${usd(eq)}`); this.tag.textContent = `Backtest from $100,000, ${R.real ? "real option quotes" : "modelled option prices"}`;
  }
  reelStep(dt) { const { tm } = this; if (tm.on && !tm.wait) { tm.at = Math.min(tm.at + dt * 5.5 * tm.speed, tm.n - 1); if (tm.at >= tm.n - 1) { tm.on = false; tm.play.textContent = "Play again"; } } const i = Math.floor(tm.at + 1e-6); if (i !== tm.shown) this.turnTo(i); const f = tm.at - i, y = mix(tm.R.equity[i], tm.R.equity[Math.min(i + 1, tm.n - 1)], f); tm.clip.setAttribute("width", tm.X(tm.at)); tm.dot.style.left = 100 * tm.at / (tm.n - 1) + "%"; tm.dot.style.top = tm.Y(y) + "%"; }

  // ------------------------------------------------------------ mouse and touch

  hands() {
    const c = this.canvas; let last = null; c.addEventListener("pointerdown", e => { c.setPointerCapture(e.pointerId); last = [e.clientX, e.clientY]; this.pressed = true; this.moved = 0; });
    c.addEventListener("pointermove", e => { if (last) { const dx = e.clientX - last[0], dy = e.clientY - last[1]; last = [e.clientX, e.clientY]; this.moved += Math.abs(dx) + Math.abs(dy); if (this.moved > 4) { this.drag[0] = clamp(this.drag[0] - dx * .006, -1.5, 1.5); this.drag[1] = clamp(this.drag[1] + dy * .005, -.7, 1.1); this.rest = Math.max(this.rest, 20); this.tipEl.hidden = true; } } else this.hover = [e.offsetX, e.offsetY]; });
    const up = () => { if (last && this.moved <= 4 && this.pointed) this.press(this.pointed); last = null; this.pressed = false; }; c.addEventListener("pointerup", up); c.addEventListener("pointercancel", up); c.addEventListener("pointerleave", () => { this.hover = null; this.aimAt(null); });
  }
  aimAt(p) { this.pointed = p; if (this.mind.view) this.mind.focus = p?.kind === "input" ? p.i : -1; this.land.focus = p?.kind === "path" ? p.i : -1; this.canvas.style.cursor = p ? "pointer" : "grab"; if (!p) this.tipEl.hidden = true; }
  press(p) { if (p.kind === "trade" && !this.tm) { const x = this.plan?.exits.find(x => String(x.trade.id) === p.i); if (x) { this.sym = x.trade.sym; this.symSeg.set(this.sym); this.touch(); this.script(async w => { const key = "t" + x.trade.id; let d = this.deals.get(key); if (!d || d.asof !== this.plan.asof) { d = deal(await this.api("outlook/" + x.trade.id)); d.asof = this.plan.asof; this.deals.set(key, d); } this.land.set(d); this.land.clock = 0; this.land.slam = d.legs.map(() => 9); this.look(); this.facts(); await this.fly(w, "land", 1.5); this.words(); await this.tour(w); }); } } }
  tipWords(p) {
    const M = this.mind.view; if (p.kind === "input") { const w = M.why[p.i], a = Math.abs(w.odd), b = Math.abs(w.push); return [w.label, w.text && ["Now", w.text], ["Compared with normal", a < .5 ? "about average" : `${num(a, 1)} sd ${w.odd > 0 ? "high" : "low"}`], ["Pull", b < .01 ? "none today" : `${num(b, 2)} towards ${w.push > 0 ? "calls" : "put spreads"}`]]; }
    if (p.kind === "model") { const v = M.votes[p.i]; return [v.name, ["Vote", v.value.toFixed(2)], ["Meaning", `calls look better than on ${pct(v.value)} of past days`]]; } if (p.kind === "path") { const q = this.land.path[p.i], e = this.land.trade.engine; return [`After ${day(q.day)}`, ["Ended", q.out > 0 ? "take profit" : q.out < 0 ? "stop" : "time limit"], ["After", plural(q.end, "trading day")], ["Result", `${signed(100 * q.result, 0, "%")} of ${of(e)}`]]; }
    const x = this.plan?.exits.find(x => String(x.trade.id) === p.i); return x && [deal({ trade: x.trade }).name, ["Result now", x.pnl == null ? "no quote" : usdSigned(x.pnl)], ["Day", `${x.day} of ${x.sessions}`], x.odds && ["Chance of profit", pct(x.odds.p_win)]];
  }
  pointing(spots) {
    if (!this.hover || this.pressed) return; let best = null, near = 1e9; for (const q of spots) { const [x, y, w] = this.stage.project(q.at), d = Math.hypot(x - this.hover[0], y - this.hover[1]); if (w > 0 && d < q.r && d < near) { near = d; best = { ...q, x, y }; } } if ((best?.kind + "" + best?.i) !== (this.pointed?.kind + "" + this.pointed?.i)) { this.aimAt(best); const t = best && this.tipWords(best); if (t) this.tipEl.replaceChildren(h("strong", {}, t[0]), ...t.slice(1).filter(Boolean).map(([a, b]) => h("div", {}, h("span", {}, a), h("b", {}, b)))); this.tipEl.hidden = !t; }
    if (best && !this.tipEl.hidden) { const w = this.tipEl.offsetWidth, k = this.tipEl.offsetHeight, x = best.x + 18 + w > this.stage.W ? best.x - w - 18 : best.x + 18; this.tipEl.style.transform = `translate(${Math.round(Math.max(8, x))}px, ${Math.round(clamp(best.y - k / 2, 8, this.stage.H - k - 8))}px)`; }
  }

  // ------------------------------------------------------------ every frame

  start() { if (this.dead || this.running) return; this.running = true; let last = performance.now(); const loop = now => { if (!this.root.isConnected) { this.running = false; return; } requestAnimationFrame(loop); const dt = Math.min((now - last) / 1000, .1); last = now; this.frame(dt); }; requestAnimationFrame(loop); }

  frame(dt) {
    const st = this.stage, t = this.time += CALM.matches ? 0 : dt; this.fps += (1 / Math.max(dt, .001) - this.fps) * .05; if (this.rest > 0) this.rest -= dt; if (st.resize()) { this.measure(); if (this.tm) this.place(); this.pose = null; } if (!(this.beat = ((this.beat || 0) + 1) % 30)) this.measure();
    this.tick(dt); if (this.tm) this.reelStep(dt); const A = this.alpha; if (A.mind > 0) this.mind.step(dt); if (A.land > 0) this.land.step(dt, t); if (A.book > 0) this.book.step(dt, t, this.tm ? Math.max(1.6, 1.6 * this.tm.speed) : 1); this.fx.step(dt, t); this.camera(dt);
    st.frame(this.cam, this.inset, t, () => { if (A.book > 0) this.book.draw(st, A.book); if (A.land > 0) this.land.draw(st, A.land); if (A.mind > 0) this.mind.draw(st, A.mind); this.fx.draw(st); });
    const out = [], clear = !this.flight || this.flight.k > .92; if (A.mind > .8 && clear) this.mind.labels(out, !this.tm); if (A.land > .8 && clear) this.land.labels(out, num); if (A.book > .8 && clear) this.book.labels(out, !this.tm); this.labels.frame(out, st, { left: 8, top: this.hudH || 80, right: st.W - 8, bottom: st.H - (this.reel.hidden ? this.deckH || 84 : this.reel.offsetHeight) });
    if (clear) this.pointing([...(A.mind > .8 ? this.mind.spots() : []), ...(A.land > .8 ? this.land.spots() : []), ...(A.book > .8 && !this.tm ? this.book.spots() : [])]); if (this.view === "land" && !this.tm) this.tally(); this.countdown();
  }
  measure() { const hud = this.root.querySelector(".hud"); this.hudH = getComputedStyle(hud).flexDirection === "column" ? hud.offsetHeight + 14 : hud.firstChild.offsetHeight + 34; this.deckH = this.strip.parentElement.offsetHeight; }
}
