// The three things you can fly to on the live stage. Every line and dot is drawn from real numbers sent by the program.
//   Mind       the filter: 43 readings on the rim -> 5 models -> one score
//   Landscape  one trade in its box: ceiling = take profit, floor = stop, far wall = time limit; one trail per similar past day
//   Book       all open trades in one box of the same kind
import { Lines, Points, Flats, Surface, clamp, mix, mix3, add3, ease, easeOut, easeIn, smooth } from "./gl.js";

export const BLUE = [.20, .55, .93], ORANGE = [.91, .40, .14], GREEN = [.05, .74, .56], RED = [.95, .36, .37], GREY = [.46, .53, .64], WHITE = [.84, .90, 1];
const TAU = Math.PI * 2, rgba = (c, a) => [c[0], c[1], c[2], a], tint = engine => engine === "calls" ? BLUE : ORANGE;
/** From a result (share of premium or credit) to a height: +1 is the target, -1 the stop. A little more shows how far it went past. */
export const height = (v, target, stop) => { const n = v >= 0 ? v / target : v / stop, a = Math.abs(n); return a <= 1 ? n : Math.sign(n) * (1 + .2 * (1 - Math.exp(-(a - 1) / .4))); };
const side = p => p >= 0 ? BLUE : ORANGE, two = (x, goal) => (Math.abs(x - goal) < .001 ? goal : x).toFixed(2);      // once a dial has arrived it shows the exact number, rounded like everywhere else
/** A smooth curve from b to c that knows its neighbours; k: how much it swings (1 = Catmull-Rom). */
const curve = (a, b, c, d, t, k = 1) => { const u = t * t, v = u * t; return (2 * v - 3 * u + 1) * b + (v - 2 * u + t) * k * .5 * (c - a) + (3 * u - 2 * v) * c + (v - u) * k * .5 * (d - b); };

/** A dial that starts at the top: right of it means calls, left of it means put spreads. */
function dial(L, c, r, value, on, w, ticks = []) {
  const at = (v, k = 1) => { const a = (210 - 240 * v) * Math.PI / 180; return [c[0] + Math.cos(a) * r * k, c[1] + Math.sin(a) * r * k, c[2]]; }, n = Math.round(24 + r * 26);
  for (let i = 0; i < n; i++) { const a = i / n, b = (i + 1) / n; L.add(at(a), at(b), rgba(side(a - .5 + 1e-6), .34 * on), rgba(side(a - .5 + 1e-6), .34 * on), w * .55); }
  const from = Math.min(.5, value), to = Math.max(.5, value), k = Math.max(1, Math.round((to - from) * n)); for (let i = 0; i < k; i++) { const C = rgba(side(value - .5), .95 * on); L.add(at(mix(from, to, i / k)), at(mix(from, to, (i + 1) / k)), C, C, w * 1.5); }
  L.add(at(value, .86), at(value, 1.14), rgba(WHITE, on), rgba(WHITE, on), w * .8); for (const t of ticks) L.add(at(t, 1.07), at(t, 1.17), rgba(WHITE, .55 * on), rgba(WHITE, .55 * on), .8); return at;
}

// ---------------------------------------------------------------- the filter
export class Mind {
  o = [0, 0, 0]; show = { inputs: 1, votes: 1, score: 1 }; rx = 7.4; ry = 4.1; focus = -1; view = null;
  constructor() { this.lines = new Lines(); this.edges = new Lines(); this.dots = new Points(); }

  /** Make the rim as wide as the free part of the picture. */
  shape(aspect) { const rx = clamp(this.ry * aspect * .86, 3.1, 8.6); if (Math.abs(rx - this.rx) > .05) { this.rx = rx; this.layout(); } }
  get size() { return [2 * (this.rx + (this.rx > 4.5 ? 2.3 : 1.3)), 2 * (this.ry + 1.15)]; }

  set(view, instant) {
    const n = view.why.length, m = view.votes.length, by = new Float32Array(n * m); view.why.forEach((w, i) => { for (let j = 0; j < m; j++) by[i * m + j] = w.by ? w.by[j] : w.push; });
    const goal = { odd: Float32Array.from(view.why, w => w.odd), push: Float32Array.from(view.why, w => w.push), by, votes: Float32Array.from(view.votes, v => v.value), score: Float32Array.of(view.score) };
    const same = this.view && this.view.why.length === n && this.view.why.every((w, i) => w.key === view.why[i].key); this.view = view; this.goal = goal; if (!same || instant) this.now = Object.fromEntries(Object.entries(goal).map(([k, v]) => [k, v.slice()])); if (!same) { this.key = null; this.layout(); } this.dirty = true;
  }

  layout() {
    if (!this.view) return; const { rx, ry } = this, N = 1440, start = Math.PI * 1.07, P = t => [rx * Math.cos(t), ry * Math.sin(t)], len = [0]; for (let i = 1; i <= N; i++) { const a = P(start - TAU * (i - 1) / N), b = P(start - TAU * i / N); len.push(len[i - 1] + Math.hypot(a[0] - b[0], a[1] - b[1])); }
    const angle = u => { const want = u * len[N]; let a = 0, b = N; while (b - a > 1) { const c = a + b >> 1; len[c] < want ? a = c : b = c; } return start - TAU * (a + (want - len[a]) / (len[b] - len[a])) / N; };
    const order = ["Trend", "Recent moves", "Fear", "Calendar"], why = this.view.why, gap = 1.6, slots = why.length + gap * order.length; let s = gap / 2; this.node = []; this.group = [];
    for (const g of order) { const mine = why.map((w, i) => i).filter(i => why[i].group === g), a = s; for (const i of mine) { const t = angle((s + .5) / slots), p = P(t), d = Math.hypot(p[0] / rx ** 2, p[1] / ry ** 2); this.node[i] = { p: [p[0], p[1], 0], n: [p[0] / rx ** 2 / d, p[1] / ry ** 2 / d, 0], order: s / slots, r: Math.random() }; s++; } const mid = P(angle(((a + s) / 2) / slots)), pts = []; for (let i = 0; i <= 24; i++) pts.push([...P(angle(mix(a + .1, s - .1, i / 24) / slots)), 0]); this.group.push({ name: g, mid: [mid[0], mid[1], 0], n: [mid[0] / rx, mid[1] / ry], pts }); s += gap; }
    const mx = rx * .50, my = ry * .565; this.model = [90, 162, 18, 234, 306].map(d => [Math.cos(d * Math.PI / 180) * mx, Math.sin(d * Math.PI / 180) * my + .05, 1.1]); this.core = [0, .1, 2.2]; this.dirty = true;
  }

  step(dt) {
    if (!this.view) return; const k = 1 - Math.exp(-dt * 7); let far = 0; for (const [n, g] of Object.entries(this.goal)) { const v = this.now[n]; for (let i = 0; i < v.length; i++) { const d = g[i] - v[i]; if (Math.abs(d) > 1e-4) { v[i] += d * k; far = Math.max(far, Math.abs(d)); } } }
    const key = this.show.inputs + "|" + this.show.votes + "|" + this.show.score + "|" + this.focus; if (far > 2e-3 || key !== this.key) { this.key = key; this.dirty = true; } if (this.dirty) { this.dirty = false; this.build(); }
  }

  lit(i) { return ease(clamp(this.show.inputs * 1.35 - this.node[i].order) / .35); }                 // readings switch on one after the other
  voted(j) { return ease((this.show.votes * 1.9 - j * .18) / 1.1); }

  build() {
    const { lines: L, edges: E, dots: D, now, show, node, model, core } = this, m = model.length; L.clear(); E.clear(); D.clear(); const any = this.focus >= 0;
    for (const g of this.group) L.path(g.pts, rgba(GREY, .28), .6);
    node.forEach((q, i) => {
      const on = this.lit(i), odd = Math.min(Math.abs(now.odd[i]) / 2.6, 1), p = clamp(now.push[i] / .22, -1, 1), c = mix3(GREY, side(p), Math.abs(p) ** .55), dim = any && this.focus !== i ? .25 : 1, wait = 1 - on;
      const tip = add3(q.p, [q.n[0] * (.12 + .85 * odd) * on, q.n[1] * (.12 + .85 * odd) * on, 0]); L.add(add3(q.p, [q.n[0] * .09, q.n[1] * .09, 0]), tip, rgba(c, .9 * on * dim), rgba(c, .35 * on * dim), 1.7); D.add(q.p, c, (.25 + .75 * on) * dim, 7 + 6 * Math.abs(p) * on, 1);
      if (on > 0 && on < 1) { const far = 2.6 * wait * wait; D.add(add3(q.p, [q.n[0] * far, q.n[1] * far, 1.2 * far]), WHITE, 1, 9, .6); }
      for (let j = 0; j < m; j++) {
        const v = now.by[i * m + j], a = Math.min(Math.abs(v) / .42, 1), C = side(v), bright = (.022 + .42 * a ** 1.3) * on * dim * mix(.35, 1, this.voted(j)) * (any && this.focus === i ? 2 : 1); if (bright < .006) continue;
        const A = q.p, Z = model[j], b = [A[0] * .62, A[1] * .62, .25], cc = [Z[0] + (A[0] - Z[0]) * .20, Z[1] + (A[1] - Z[1]) * .20, Z[2] * .92], n = 14; let last = A;
        for (let s = 1; s <= n; s++) { const t = s / n, u = 1 - t, x = [0, 1, 2].map(k => u ** 3 * A[k] + 3 * u * u * t * b[k] + 3 * u * t * t * cc[k] + t ** 3 * Z[k]); E.add(last, x, rgba(C, bright * mix(.55, 1, t)), rgba(C, bright * mix(.55, 1, t)), .55 + .75 * a, (s - 1) / n, t, q.r + j * .37, a * (on > .9 ? 1 : 0), .35 + .3 * q.r, 1); last = x; }
      }
    });
    model.forEach((p, j) => { const on = this.voted(j), v = mix(.5, now.votes[j], on), strong = Math.abs(v - .5) * 2, C = side(v - .5); dial(L, p, .44, v, mix(.3, 1, on), 1.5); const n = 10; for (let s = 0; s < n; s++) { const f = t => [mix(p[0], core[0], .22 + t * .50), mix(p[1], core[1], .22 + t * .50), mix(p[2], core[2], t)]; E.add(f(s / n), f((s + 1) / n), rgba(C, (.14 + .6 * strong) * on), rgba(C, (.14 + .6 * strong) * on), .8 + 1.6 * strong, s / n, (s + 1) / n, j * .2, strong * on, .8, 1); } });
    const v = mix(.5, now.score[0], ease(show.score)); dial(L, core, 1.12, v, mix(.35, 1, show.score), 2.6, [.5, .67, .8]); D.add(core, side(v - .5), .30 * show.score * (.3 + Math.abs(v - .5) * 1.6), 150, 0);
  }

  draw(st, alpha) { if (!this.view || alpha <= 0) return; st.draw(this.edges, { origin: this.o, alpha, mode: 2 }); st.draw(this.lines, { origin: this.o, alpha }); st.draw(this.dots, { origin: this.o, alpha }); }

  labels(out, fine) {
    if (!this.view) return; const { view, now, show, o } = this, wide = this.rx > 4.5, v = mix(.5, now.score[0], ease(show.score));
    out.push({ id: "score", at: add3(o, add3(this.core, [0, .02, 0])), text: show.score > .02 ? two(v, view.score) : "·", cls: "score", pri: 100, solid: true }, { id: "sym", at: add3(o, add3(this.core, [0, -.62, 0])), text: view.sym, cls: "sym", pri: 99, solid: true });
    this.model.forEach((p, j) => out.push({ id: "m" + j, at: add3(o, add3(p, [0, j ? -.40 : .52, 0])), text: view.votes[j].name, value: this.voted(j) > .05 ? two(mix(.5, now.votes[j], this.voted(j)), view.votes[j].value) : "", cls: "model", pri: 90 - j, ay: j ? 0 : 1 }));
    for (const g of this.group) { const r = wide ? 1.28 : 1.12, x = Math.sign(g.n[0]) * Math.max(Math.abs(g.n[0]) - .25, 0); out.push({ id: "g" + g.name, at: add3(o, [g.mid[0] + g.n[0] * r, g.mid[1] + g.n[1] * r, 0]), text: g.name, cls: "group", pri: 80, ax: .5 - x * .66 }); }
    if (!fine) return; const rank = view.why.map((w, i) => i).sort((a, b) => Math.abs(now.push[b]) - Math.abs(now.push[a])).slice(0, wide ? 11 : 4);
    rank.forEach((i, k) => { if (this.lit(i) < .9) return; const q = this.node[i], w = view.why[i], odd = Math.min(Math.abs(now.odd[i]) / 2.6, 1), r = .3 + .85 * odd; out.push({ id: "i" + w.key, at: add3(o, [q.p[0] + q.n[0] * r, q.p[1] + q.n[1] * r, 0]), text: w.label, value: w.text, cls: "input", pri: 70 - k, ax: .5 - .5 * clamp(q.n[0] * 1.6, -1, 1), ay: .5 + .5 * clamp(q.n[1] * 1.2, -1, 1), fixed: !!this.fast }); });
  }

  /** Things that can be pointed at. */
  spots() { return this.view ? [...this.node.map((q, i) => ({ kind: "input", i, at: add3(this.o, q.p), r: 16 })), ...this.model.map((p, i) => ({ kind: "model", i, at: add3(this.o, p), r: 34 }))] : []; }
}

// ---------------------------------------------------------------- one trade
const WIDE = 5, DEEP = 7.6, TALL = 1.8;
export class Landscape {
  o = [0, 0, 0]; clock = 0; rise = 1; box = 1; slam = []; focus = -1; trade = null;
  constructor() { this.frame = new Lines(); this.walls = new Flats(); this.sheet = new Surface(); this.trails = new Lines(); this.planes = new Flats(); this.edges = new Lines(); this.dots = new Points(); this.hot = new Lines(); }
  get size() { return [2 * WIDE + 2.6, 2 * TALL + 2.4]; }

  /** t: {sym, engine, legs, odds, key} with odds from the program: value sheet, 180 of the 1,000 similar days and the chances. */
  set(t) {
    const o = t.odds, g = o.grid, H = this.H = g.value.length - 1, spot = o.spot, reach = Math.max(spot - g.price[0], g.price.at(-1) - spot), R = Math.max(reach, ...t.legs.map(l => Math.min(Math.abs(l.strike - spot) * 1.12, reach * 1.5))); this.trade = t; this.focus = -1; this.slam = t.legs.map(() => 1); this.pop = null;
    this.X = p => clamp((p - spot) / R, -1.02, 1.02) * WIDE; this.Z = d => -d / H * DEEP; this.R = R; const Y = v => TALL * height(v, o.target, o.stop), { X, Z } = this; this.start = [0, Y(o.now), 0];
    // the sheet: today's value of the trade at every price and day, drawn finely enough to look smooth
    const per = H > 7 ? 5 : 8, cols = [], rows = []; for (let j = 0; j < g.price.length - 1; j++) for (let s = 0; s < 2; s++) cols.push([j, s / 2]); cols.push([g.price.length - 2, 1]); const val = (r, [j, f]) => mix(g.value[r][j], g.value[r][j + 1], f), cl = r => clamp(r, 0, H);
    for (let d = 0; d < H; d++) for (let s = 0; s < per; s++) rows.push([d, s / per]); rows.push([H - 1, 1]);
    this.sheet.set(rows.reverse().map(([d, f]) => cols.map((c, i) => { const v = curve(...[-1, 0, 1, 2].map(k => clamp(height(val(cl(d + k), c), o.target, o.stop), -1.2, 1.2)), f), p = mix(g.price[c[0]], g.price[c[0] + 1], c[1]); return [X(p), v * TALL, Z(d + f), v, (d + f) / H, i / (cols.length - 1)]; })));
    // the trails
    const T = this.trails.clear(), many = v => clamp(26 / Math.max(o.paths.filter(p => p.out === v).length, 1), .42, 1); this.path = o.paths.map(p => { const C = p.out > 0 ? GREEN : p.out < 0 ? RED : GREY, pts = [[0, Y(o.now), 0], ...p.price.map((x, i) => [X(x), Y(p.value[i]), Z(i + 1)])], fly = rgba([.50, .64, .92], .17), done = rgba(C, .36 * many(p.out)), seed = Math.random(); let last = pts[0];
      for (let i = 0; i < pts.length - 1; i++) for (let s = 1; s <= 5; s++) { const q = [0, 1, 2].map(k => curve(pts[Math.max(i - 1, 0)][k], pts[i][k], pts[i + 1][k], pts[Math.min(i + 2, pts.length - 1)][k], s / 5, k < 2 ? .45 : 1)); T.add(last, q, fly, done, .62, i + (s - 1) / 5, i + s / 5, seed, p.end); last = q; }
      return { pts, C, end: p.end, out: p.out, day: p.day, result: p.result, seed }; });
    this.furniture(); return this;
  }

  furniture() {
    const { frame: F, walls: W, X, Z, H, trade: t } = this, spot = t.odds.spot; F.clear(); W.clear(); const w = WIDE, y = TALL, d = -DEEP;
    for (const [h, c, a] of [[-y, RED, .5], [y, GREEN, .5]]) { const C = rgba(c, a), Q = [[-w, h, 0], [w, h, 0], [w, h, d], [-w, h, d]]; for (let i = 0; i < 4; i++) F.add(Q[i], Q[(i + 1) % 4], C, C, .9); W.quad(Q, rgba(c, h < 0 ? .055 : .03)); for (let k = 1; k < H; k++) F.add([-w, h, Z(k)], [w, h, Z(k)], rgba(c, .13), rgba(c, .13), .6); }
    for (const [x, z] of [[-w, 0], [w, 0], [-w, d], [w, d]]) F.add([x, -y, z], [x, y, z], rgba(GREY, .34), rgba(GREY, .34), .7); W.quad([[-w, -y, d], [w, -y, d], [w, y, d], [-w, y, d]], [rgba(GREY, .04), rgba(GREY, .04), rgba(GREY, .10), rgba(GREY, .10)]);
    const span = 2 * this.R, raw = span / 6, p10 = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(k => k * p10).find(v => v >= raw); this.ticks = []; for (let p = Math.ceil((spot - this.R) / step) * step; p <= spot + this.R; p += step) { this.ticks.push(p); F.add([X(p), -y, 0], [X(p), -y, d], rgba(GREY, .13), rgba(GREY, .13), .6); F.add([X(p), -y, 0], [X(p), -y - .09, .12], rgba(GREY, .6), rgba(GREY, .6), .8); }
    F.add([0, -y, 0], [0, y, 0], rgba(WHITE, .5), rgba(WHITE, .5), .8); F.add([0, -y, 0], [0, -y, d], rgba(WHITE, .22), rgba(WHITE, .22), .7);
  }

  step(dt, time) {
    if (!this.trade) return; const { planes: P, edges: E, dots: D, hot: K, X, trade: t, clock } = this; P.clear(); E.clear(); D.clear(); K.clear();
    t.legs.forEach((l, i) => { const s = this.slam[i]; if (s <= 0) return; const x = X(l.strike), c = l.side > 0 && t.legs.length > 1 ? GREY : tint(t.engine), up = (1 - easeIn(s)) * 7, a = clamp(s * 3), hit = Math.exp(-Math.max(s - 1, 0) * 5), lo = -TALL + up, hi = TALL + up; P.quad([[x, lo, 0], [x, lo, -DEEP], [x, hi, -DEEP], [x, hi, 0]], [rgba(c, .16 * a), rgba(c, .08 * a), rgba(c, .16 * a), rgba(c, .30 * a)]); const Q = [[x, lo, 0], [x, hi, 0], [x, hi, -DEEP], [x, lo, -DEEP]]; for (let k = 0; k < 4; k++) E.add(Q[k], Q[(k + 1) % 4], rgba(c, (k ? .45 : .95) * a), rgba(c, (k === 3 ? .45 : .95 - k * .25) * a), 1.1 + 2 * hit * (s >= 1 ? 1 : 0)); });
    D.add(this.start, WHITE, this.box, 15 + 2 * Math.sin(time * 3), 1);
    if (clock > 0) for (const p of this.path) {
      if (clock < p.end) { const i = Math.floor(clock), f = clock - i, a = p.pts[i], b = p.pts[Math.min(i + 1, p.pts.length - 1)]; D.add(mix3(a, b, f), [.72, .82, 1], .5, 5.5, .4); }
      else { const age = clock - p.end, z = p.pts.at(-1), pop = Math.exp(-age * 5); D.add(z, p.C, .55 + .9 * pop, 6 + 22 * pop, 1 - .6 * pop); }
    }
    if (this.focus >= 0 && clock > 0) { const p = this.path[this.focus]; for (let i = 1; i < p.pts.length; i++) K.add(p.pts[i - 1], p.pts[i], rgba(WHITE, .9), rgba(WHITE, .9), 1.5); D.add(p.pts.at(-1), WHITE, 1, 18, 1); }
  }

  draw(st, alpha) {
    if (!this.trade || alpha <= 0) return; const { o } = this, t = this.trade, A = alpha * this.box;
    st.draw(this.walls, { origin: o, alpha: A }); st.draw(this.frame, { origin: o, alpha: A }); st.draw(this.sheet, { origin: o, alpha: alpha * .95, rise: this.rise, sweep: this.clock > 0 && this.clock < this.H ? this.clock : 0, days: this.H, up: GREEN, down: RED, flatc: GREY });
    st.draw(this.planes, { origin: o, alpha }); if (this.clock > 0) st.draw(this.trails, { origin: o, alpha: alpha * (this.focus >= 0 ? .35 : 1), mode: 1, reveal: this.clock }); st.draw(this.edges, { origin: o, alpha }); st.draw(this.hot, { origin: o, alpha }); st.draw(this.dots, { origin: o, alpha });
  }

  /** How the replays shown so far have ended: [target, stop, time]. */
  tally() { const n = [0, 0, 0]; for (const p of this.path || []) if (p.end <= this.clock) n[p.out > 0 ? 0 : p.out < 0 ? 1 : 2]++; return n; }

  labels(out, fmt) {
    const { trade: t, o, X, Z, H } = this; if (!t || this.box < .5) return; const put = (id, p, text, cls, pri, more) => out.push({ id: "l" + id, at: add3(o, p), text, cls, pri, ...more });
    put("spot", [0, -TALL - .42, .1], `${t.sym} ${fmt(t.odds.spot)} now`, "tick now", 60); this.ticks.forEach((p, i) => put("x" + i, [X(p), -TALL - .42, .1], fmt(p, 0), "tick", 20 - Math.abs(i - this.ticks.length / 2)));
    t.legs.forEach((l, i) => this.slam[i] >= 1 && put("k" + i, [X(l.strike), TALL + .18, 0], l.text, "strike", 85 - i, { ay: 1 }));
    put("up", [WIDE, TALL, Z(H * .42)], t.words.target, "wall up", 70, { ax: 0, dx: 10 }); put("dn", [WIDE, -TALL, Z(H * .42)], t.words.stop, "wall down", 70, { ax: 0, dx: 10 }); put("tm", [WIDE * .0, TALL + .15, -DEEP], t.words.time, "wall", 50, { ay: 1 });
    for (let d = 1; d <= H; d++) put("d" + d, [-WIDE, -TALL, Z(d)], d === 1 ? "1 day" : String(d), "tick", 30 - d, { ax: 1, dx: -8 });
  }
  spots() { return this.trade && this.clock > this.H ? this.path.map((p, i) => ({ kind: "path", i, at: add3(this.o, p.pts.at(-1)), r: 13 })) : []; }
}

// ---------------------------------------------------------------- all open trades
const BAYS = [["SPY", "calls"], ["QQQ", "calls"], ["SPY", "spreads"], ["QQQ", "spreads"]], LANE = .56, BAY = 5 * LANE + .5, LONG = 6.4;
export class Book {
  o = [0, 0, 0]; item = new Map(); hidden = new Set();
  constructor() { this.lines = new Lines(); this.flats = new Flats(); this.live = new Lines(); this.dots = new Points(); this.room = new Flats(); this.furnish(); }
  get size() { return [4 * BAY + 1.6, 2 * TALL + 2.6]; }
  x(bay, lane) { return (bay - 1.5) * BAY + (lane - 2) * LANE; }

  furnish() {
    const L = this.lines, F = this.flats, d = -LONG; for (let b = 0; b < 4; b++) { const a = this.x(b, 0) - LANE / 2, z = this.x(b, 4) + LANE / 2, c = tint(BAYS[b][1]);
      for (const [h, C, k] of [[-TALL, RED, .5], [TALL, GREEN, .5]]) { const Q = [[a, h, 0], [z, h, 0], [z, h, d], [a, h, d]]; for (let i = 0; i < 4; i++) L.add(Q[i], Q[(i + 1) % 4], rgba(C, k), rgba(C, k), .8); F.quad(Q, rgba(C, h < 0 ? .06 : .035)); }
      for (let i = 0; i < 5; i++) { const x = this.x(b, i); L.add([x, -TALL, 0], [x, -TALL, d], rgba(c, .16), rgba(c, .06), .6); } F.quad([[a, -TALL, d], [z, -TALL, d], [z, TALL, d], [a, TALL, d]], rgba(GREY, .06)); for (const x of [a, z]) L.add([x, -TALL, d], [x, TALL, d], rgba(GREY, .28), rgba(GREY, .28), .6); }
  }

  /** list: [{id, sym, engine, pts: [[share of the time limit, height]...], info}]. New ones appear, others glide to their new place; whatever is missing leaves. */
  sync(list, quick) {
    const seen = new Set(); for (const t of list) { seen.add(String(t.id)); let q = this.item.get(String(t.id)); if (!q) { const bay = BAYS.findIndex(b => b[0] === t.sym && b[1] === t.engine), used = new Set([...this.item.values()].filter(x => x.bay === bay && !x.gone).map(x => x.lane)); let lane = [2, 1, 3, 0, 4].find(l => !used.has(l)) ?? 2; q = { id: String(t.id), bay, lane, age: quick ? 9 : 0, head: t.pts.at(-1).slice(), c: tint(t.engine) }; this.item.set(q.id, q); } q.pts = t.pts; q.info = t.info; q.goal = t.pts.at(-1); if (quick && !q.gone) q.head = q.goal.slice(); }
    for (const q of this.item.values()) if (!seen.has(q.id) && !q.gone) { if (quick) this.item.delete(q.id); else q.gone = { t: 0, out: 0 }; }
  }
  clear() { this.item.clear(); }
  place(q) { return [this.x(q.bay, q.lane), q.head[1] * TALL, -q.head[0] * LONG]; }
  spot(id) { const q = this.item.get(String(id)); return q ? add3(this.o, this.place(q)) : null; }
  /** Let a trade leave through the ceiling (1), the floor (-1) or the far wall (0). */
  leave(id, out, at) { const q = this.item.get(String(id)); if (!q || q.gone) return null; if (at) q.goal = at; q.gone = { t: 0, out }; return q; }

  step(dt, time, speed = 1) {
    const L = this.live, D = this.dots; L.clear(); D.clear(); const k = 1 - Math.exp(-dt * 6 * speed);
    for (const q of this.item.values()) {
      q.age += dt; const g = q.gone; if (g) { g.t += dt * speed; if (g.t > 1.1) { this.item.delete(q.id); continue; } } if (this.hidden.has(q.id)) continue;
      const goal = g ? [g.out ? q.goal[0] : 1, g.out ? g.out * 1.12 : q.goal[1]] : q.goal; q.head[0] += (goal[0] - q.head[0]) * k; q.head[1] += (goal[1] - q.head[1]) * k;
      const c = g && g.out ? (g.out > 0 ? GREEN : RED) : q.c, a = g ? 1 - smooth(.45, 1.1, g.t) : clamp(q.age * 2), x = this.x(q.bay, q.lane), P = p => [x, p[1] * TALL, -p[0] * LONG], pts = [...q.pts.slice(0, -1).filter(p => p[0] <= q.head[0] + 1e-6), q.head]; for (let i = 1; i < pts.length; i++) L.add(P(pts[i - 1]), P(pts[i]), rgba(c, .7 * a), rgba(c, a), 2.1);
      const h = this.place(q); if (!g) { L.add(h, [x, h[1], -LONG], rgba(c, .40 * a), rgba(c, .05 * a), .7); L.add(h, [x, -TALL, h[2]], rgba(c, .30 * a), rgba(c, .10 * a), .7); } const born = Math.exp(-q.age * 3), pop = g ? Math.exp(-g.t * 4) : 0; D.add(h, c, a, 27 + 30 * born + 30 * pop + 2 * Math.sin(time * 2.4 + x), 1); D.add(h, c, .30 * a, 78, 0); D.add(P(q.pts[0]), GREY, .5 * a, 7, 1);
    }
  }
  draw(st, alpha) { if (alpha <= 0) return; const { o: origin } = this; st.draw(this.flats, { origin, alpha }); st.draw(this.lines, { origin, alpha }); st.draw(this.live, { origin, alpha }); st.draw(this.dots, { origin, alpha }); }

  labels(out, names) {
    BAYS.forEach(([s, e], b) => out.push({ id: "b" + b, at: add3(this.o, [this.x(b, 2), -TALL - .42, .1]), text: `${s} ${e === "calls" ? "calls" : "put spreads"}`, cls: "tick now", pri: 60 }));
    const r = this.x(3, 4) + LANE / 2; out.push({ id: "bu", at: add3(this.o, [r, TALL, -LONG * .3]), text: "Take profit", cls: "wall up", pri: 58, ax: 0, dx: 10 }, { id: "bd", at: add3(this.o, [r, -TALL, -LONG * .3]), text: "Stop", cls: "wall down", pri: 58, ax: 0, dx: 10 }, { id: "bt", at: add3(this.o, [0, TALL + .12, -LONG]), text: "Time limit", cls: "wall", pri: 40, ay: 1 });
    if (names) for (const q of this.item.values()) if (q.info && !q.gone && !this.hidden.has(q.id)) out.push({ id: "t" + q.id, at: add3(this.o, this.place(q)), text: q.info.name, value: q.info.value, cls: "deal", pri: 75 - q.lane, ay: 1, dy: -16 });
  }
  spots() { return [...this.item.values()].filter(q => !q.gone).map(q => ({ kind: "trade", i: q.id, at: add3(this.o, this.place(q)), r: 20 })); }
}

// ---------------------------------------------------------------- bursts, rings and flying orbs
export class Effects {
  constructor() { this.bits = []; this.rings = []; this.dots = new Points(); this.lines = new Lines(); this.orb = null; }
  burst(p, c, n = 60, v = 4) { for (let i = 0; i < n; i++) { const a = Math.random() * TAU, z = Math.random() * 2 - 1, r = Math.sqrt(1 - z * z), s = v * (.25 + Math.random()); this.bits.push({ p: p.slice(), v: [Math.cos(a) * r * s, Math.sin(a) * r * s, z * s], c, t: 0, life: .5 + Math.random() * .9 }); } if (this.bits.length > 1500) this.bits.splice(0, this.bits.length - 1500); }
  ring(p, c, r = 5, dur = 1.1, flat = true) { this.rings.push({ p, c, r, dur, flat, t: 0 }); }
  step(dt, time) {
    const D = this.dots.clear(), L = this.lines.clear(); this.bits = this.bits.filter(b => (b.t += dt) < b.life); for (const b of this.bits) { const k = Math.exp(-2.4 * dt); for (let i = 0; i < 3; i++) { b.p[i] += b.v[i] * dt; b.v[i] *= k; } b.v[1] -= 1.6 * dt; const f = 1 - b.t / b.life; D.add(b.p, b.c, f, 4 + 5 * f, .8); }
    this.rings = this.rings.filter(r => (r.t += dt) < r.dur); for (const r of this.rings) { const f = r.t / r.dur, R = r.r * easeOut(f), a = (1 - f) ** 1.6, n = 72; for (let i = 0; i < n; i++) { const q = j => { const t = TAU * j / n, u = Math.cos(t) * R, v = Math.sin(t) * R; return r.flat ? [r.p[0] + u, r.p[1], r.p[2] + v] : [r.p[0] + u, r.p[1] + v, r.p[2]]; }; L.add(q(i), q(i + 1), rgba(r.c, a), rgba(r.c, a), 1 + 3 * (1 - f)); } }
    const o = this.orb; if (o) { D.add(o.p, o.c, 1, o.size + 3 * Math.sin(time * 9), 1); D.add(o.p, o.c, .5, o.size * 3, 0); o.tail.push(o.p.slice()); if (o.tail.length > 34) o.tail.shift(); for (let i = 1; i < o.tail.length; i++) L.add(o.tail[i - 1], o.tail[i], rgba(o.c, .8 * i / o.tail.length), rgba(o.c, .8 * (i + 1) / o.tail.length), 2.4 * i / o.tail.length); }
  }
  draw(st) { st.draw(this.lines, { fog: .01 }); st.draw(this.dots, { fog: .01 }); }
}
