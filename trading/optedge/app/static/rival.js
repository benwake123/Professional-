// The challenger's page: the race against the main account, the mixed funds, the month in bonds, its trades, and what it would have done before.
import { h, num, signed, usd, usdSigned, pct, day, lineChart, columnChart, dataTable } from "./charts.js";
import { tile, fact, fold, verdict, section, card, table, plural } from "./parts.js";
import { deal } from "./live.js";
import { ease, mix } from "./gl.js";
import { DIFFERENT } from "./content.js";

const short = d => day(d, { month: "short", day: "numeric" }), wide = d => day(d, { weekday: "short", month: "short", day: "numeric" }), s1 = v => signed(v, 1, "%"), tone = v => v > 0 ? "up" : v < 0 ? "down" : null, still = matchMedia("(prefers-reduced-motion: reduce)");
const ENGINE = { calls: "calls", spreads: "put spreads", bondcalls: "bond calls", bondputs: "bond puts" };

// ---------------------------------------------------------------- the mixed funds: one bead on one wire each
const FULL = .67, ROOM = 74;                                      // from here on calls are bought in double size; height of the strip with the past year
const colour = name => { const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim(), n = parseInt(v.slice(1), 16); return [n >> 16, n >> 8 & 255, n & 255]; }, css = (c, a = 1) => `rgba(${c.map(Math.round).join(",")},${a})`, blend = (a, b, t) => a.map((x, i) => mix(x, b[i], t));

class Herd {
  constructor() {
    this.canvas = h("canvas", { "aria-hidden": "true" }); this.when = h("b"); this.says = h("span"); this.go = h("button", { class: "btn", type: "button", onclick: () => this.playing ? this.stop() : this.play(0, 70) }, "Play the last year");
    this.range = h("input", { type: "range", min: "0", step: "1", "aria-label": "Day of the last year", oninput: e => { this.stop(); this.at = +e.target.value; this.paint(); } });
    this.root = h("div", { class: "card herd" }, h("div", { class: "between" }, h("p", { class: "now" }, this.when, this.says), this.go), h("div", { class: "wires" }, this.canvas, this.range)); this.at = 0; new ResizeObserver(() => this.paint()).observe(this.canvas);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.paint());
  }
  feed(f) {
    const first = !this.f; this.f = f; this.n = f.past.length - 1; this.range.max = String(this.n); if (this.playing) return; this.at = this.n;
    if (first && !still.matches) this.play(Math.max(this.n - 60, 0), 90); else this.paint();
  }
  play(from, pace) { cancelAnimationFrame(this.frame); this.playing = true; this.go.textContent = "Stop"; let t0 = null; const step = t => { t0 ??= t; this.at = Math.min(from + (t - t0) / pace, this.n); this.paint(); if (this.at >= this.n || !this.playing) this.stop(); else this.frame = requestAnimationFrame(step); }; this.frame = requestAnimationFrame(step); }
  stop() { cancelAnimationFrame(this.frame); this.playing = false; this.go.textContent = "Play the last year"; if (this.f) this.paint(); }
  tell(k) {
    const [d, gap, hungry] = this.f.past[k], more = hungry >= FULL; this.when.textContent = wide(d); this.says.textContent = ` They hold ${num(60 + gap, 1)}% stocks on average, fewer than on ${pct(hungry)} of the last three years’ days. ${more ? "They have to buy: calls in double size." : "Calls in single size."}`; this.range.value = String(k); this.range.setAttribute("aria-valuetext", `${wide(d)}, ${pct(hungry)}`);
  }
  paint() {
    const c = this.canvas, W = c.clientWidth, H = c.clientHeight; if (!W || !this.f) return; const r = devicePixelRatio || 1; if (c.width !== Math.round(W * r) || c.height !== Math.round(H * r)) { c.width = Math.round(W * r); c.height = Math.round(H * r); }
    const g = c.getContext("2d"), f = this.f, blue = colour("--s1"), orange = colour("--s2"), grey = colour("--axis"), ink = colour("--ink"), ink2 = colour("--ink-2"), k = Math.floor(this.at), z = Math.min(k + 1, this.n), t = this.at - k, A = f.funds[k], B = f.funds[z], top = 30, low = H - ROOM - 34, X = v => 10 + (W - 20) * (v - 56.9) / 6.2, Y = i => top + (low - top) * i / (A.length - 1);
    g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); g.font = "12px system-ui, sans-serif"; g.textBaseline = "alphabetic"; this.tell(Math.round(this.at));
    g.fillStyle = css(ink2); g.textAlign = "left"; g.fillText(W > 520 ? "◀ Too few stocks: they have to buy" : "◀ have to buy", X(57), 14); g.textAlign = "right"; g.fillText(W > 520 ? "Too many stocks: they have to sell ▶" : "have to sell ▶", X(63), 14); g.textAlign = "center"; g.fillText("60%", X(60), 14);
    g.strokeStyle = css(grey); g.lineWidth = 1; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(X(60), top - 9); g.lineTo(X(60), low + 9); g.stroke(); g.setLineDash([]);
    let sum = 0; A.forEach((a, i) => {                             // a fund that has reached the end of its wire trades: it jumps back to 60% first, and only then moves with the market
      const l = f.limits[i], y = Y(i), hit = Math.abs(a - 60) >= l - .006 && l > .15, b = B[i], x = hit ? (t < .45 ? mix(a, 60, ease(t / .45)) : mix(60, b, ease((t - .45) / .55))) : mix(a, b, t), d = x - 60, hue = blend(grey, d < 0 ? blue : orange, Math.min(1, .25 + Math.abs(d) / 1.1)); sum += x;
      g.strokeStyle = css(grey, .75); g.beginPath(); g.moveTo(X(60 - l), y); g.lineTo(X(60 + l), y); for (const e of [-l, l]) { g.moveTo(X(60 + e), y - 3); g.lineTo(X(60 + e), y + 3); } g.stroke();
      if (hit && t > 0 && t < .8) { g.strokeStyle = css(hue, (.8 - t) * .9); g.lineWidth = 2; g.beginPath(); g.arc(X(a), y, 4 + 15 * t, 0, 7); g.stroke(); g.beginPath(); g.moveTo(X(a), y); g.lineTo(X(x), y); g.stroke(); g.lineWidth = 1; }
      g.fillStyle = css(hue); g.beginPath(); g.arc(X(x), y, 4.6, 0, 7); g.fill();
    });
    const m = X(sum / A.length); g.fillStyle = css(ink); g.beginPath(); g.moveTo(m, low + 7); g.lineTo(m - 6, low + 17); g.lineTo(m + 6, low + 17); g.fill(); g.textAlign = m > W * .6 ? "right" : "left"; g.fillText("Average", m + (m > W * .6 ? -11 : 11), low + 18);
    const s0 = H - ROOM + 14, s9 = H - 6, P = f.past, U = i => 10 + (W - 20) * i / this.n, V = q => s9 - (s9 - s0) * q; g.fillStyle = css(blue, .13); g.fillRect(10, V(1), W - 20, V(FULL) - V(1)); g.fillStyle = css(ink2); g.textAlign = "left"; g.fillText(W > 520 ? "Shortage of stocks over the last year. In the blue band: calls in double size" : "Shortage of stocks. Blue band: calls in double size", 10, s0 - 6);
    const path = (a, z) => { g.beginPath(); for (let i = a; i <= z; i++) i > a ? g.lineTo(U(i), V(P[i][2])) : g.moveTo(U(i), V(P[i][2])); g.stroke(); }; g.lineJoin = "round"; g.lineWidth = 1.5; g.strokeStyle = css(grey); path(0, this.n); g.strokeStyle = css(blue); g.lineWidth = 2; path(0, k);
    const px = U(this.at), py = V(mix(P[k][2], P[z][2], t)); g.strokeStyle = css(grey); g.lineWidth = 1; g.beginPath(); g.moveTo(px, s0); g.lineTo(px, s9); g.stroke(); g.fillStyle = css(blue); g.beginPath(); g.arc(px, py, 5, 0, 7); g.fill();
  }
}
let herd; const flock = f => { herd ||= new Herd(); if (herd.f?.past.at(-1).join() !== f.past.at(-1).join()) herd.feed(f); return herd.root; };

// ---------------------------------------------------------------- the month in bonds
let slid = null;                                                 // how far the strip was moved by hand; until then it shows today
function month(r) {
  const c = r.calendar, f = r.flow, end = c.findIndex(x => x.call === "sell"), today = c.findIndex(x => x.d === r.session), buy = c.findIndex(x => x.call === "buy"), led = f?.lead ?? null, was = f?.before ?? null, col = (a, z) => ({ gridColumn: `${a + 1} / ${z + 2}` });
  const bar = (kind, a, z, text, off) => h("div", { class: `bar ${kind}${off ? " off" : ""}`, style: col(a, z), title: `${text}: ${wide(c[a].d)} to ${wide(c[z].d)}` }, text);
  const lead = f && (led ?? (f.day >= 1 ? f.month.stocks - f.month.bonds : null)), points = v => `${num(Math.abs(v), 1)} points ${v >= 0 ? "ahead" : "behind"}`;
  const strip = h("div", { class: "scroll", onscroll: () => { if (strip.matches(":hover, :focus-within, :active")) slid = strip.scrollLeft; } }, h("div", { class: "month", style: { gridTemplateColumns: `repeat(${c.length}, minmax(25px, 1fr))` }, role: "img", "aria-label": `Bond call from ${wide(c[buy].d)} to ${wide(c[end].d)}, then a bond put until ${wide(c.at(-1).d)} if stocks were ahead` },
    c.map((x, i) => h("div", { class: "d" + (i === today ? " today" : "") + (i < today ? " past" : ""), style: { gridColumn: i + 1, gridRow: "1 / 4" } }, h("small", {}, day(x.d, { weekday: "narrow" })), h("b", {}, day(x.d, { day: "numeric" })), (i === 0 || x.d.slice(5, 7) !== c[i - 1].d.slice(5, 7)) && h("em", {}, day(x.d, { month: "short" })))),
    bar("put", 0, 5, was == null || was > 0 ? "Bond put" : "No put", was != null && was <= 0), bar("cmp", 14, 15, "Compare"), bar("call", buy, end, "Bond call"), bar("put next", end, c.length - 1, led == null ? "Bond put if stocks are ahead" : led > 0 ? "Bond put" : "No put", led != null && led <= 0)));
  requestAnimationFrame(() => { strip.scrollLeft = slid ?? strip.scrollWidth * (today + .5) / c.length - strip.clientWidth / 2; });
  return card(strip,
    f ? h("dl", { class: "facts three" }, fact("Stocks this month", s1(f.month.stocks), "S&P 500"), fact("Long Treasury bonds", s1(f.month.bonds), "TLT, with its dividends"), fact(led == null ? "Stocks so far" : "After 15 trading days", points(lead), led == null ? `day ${f.day}; it counts on day 15` : led > 0 ? `so a bond put follows on ${wide(c[end].d)}` : "so there is no bond put this month")) : h("p", { class: "foot" }, "Bond prices are missing right now."));
}
const around = a => lineChart({ title: "What long bonds did around the end of a month", sub: `Average move of TLT since ${a.since}, against the last close of the month. After months in which stocks were ahead, bonds were bought until that close and gave it back within a week.`, x: a.days, xTicks: a.days.map((d, i) => [i, d === 0 ? "Last day" : d % 2 ? "" : signed(d)]).filter(t => t[1]), xFmt: d => d === 0 ? "Last trading day of the month" : `${plural(Math.abs(d), "trading day")} ${d < 0 ? "before" : "after"}`, series: [{ name: `Stocks were ahead, ${num(a.n[0])} months`, color: "var(--s1)", values: a.ahead }, { name: `Bonds were ahead, ${num(a.n[1])} months`, color: "var(--s2)", values: a.behind }], fmt: v => signed(v, 1, "%"), tipFmt: v => signed(v, 2, "%"), marks: [{ at: 0, label: "" }], endLabels: false, height: 280 });

// ---------------------------------------------------------------- its decisions and trades
function order(e, r) {
  const k = e.action === "ENTER" ? e.ticket : null, d = k && deal(k), g = k?.legs[0], sold = e.engine === "spreads", [kind, word] = { ENTER: ["enter", "Would enter"], NONE: ["none", "No new trade"], DONE: ["done", "Trade is on"], WAIT: ["wait", e.blind ? "Waiting for quotes" : "No trade"], TOO_SMALL: ["none", "Account too small"] }[e.action] || ["none", e.action];
  return h("article", { class: "card order" }, h("header", {}, h("div", {}, h("strong", {}, e.sym), h("span", { class: "muted" }, e.sym === "TLT" ? " Long bonds" : "")), verdict(kind, word)), h("p", {}, e.say), e.reason !== e.say && h("p", { class: "muted" }, e.reason),
    k && h("dl", { class: "facts" }, fact("Trade", `${num(k.contracts)} × ${d.name}`, `expires ${short(g.expiry)}${k.units > 1 ? ", double size" : ""}`), fact("Chance of profit", pct(k.odds?.p_win), k.odds && `after ${num(k.odds.days)} ${e.sym === "TLT" ? "past month-ends" : "similar days"}`), fact("Take profit", usdSigned(d.up), sold ? `${pct(k.target)} of the credit kept` : `+${pct(k.target)} of the premium`), fact("Stop", usdSigned(-d.down), sold ? `a loss of ${num(k.stop)} times the credit` : `−${pct(k.stop)} of the premium`), fact("Out by", wide(k.last_day)), fact("Worst case", usdSigned(-100 * k.contracts * k.maxloss), `${pct(100 * k.contracts * k.maxloss / r.equity, 1)} of the account`)));
}
const WHY = { target: "Took profit", stop: "Stop", time: "Time limit", expired: "Expired worthless" }, name = t => deal({ trade: t }).name;
const open = r => table(dataTable({ head: ["Trade", "Contracts", "Opened", "Out by", "Now", "Share", "What happens"], right: [1, 4, 5], rows: r.exits.map(x => [name(x.trade), num(x.trade.contracts), short(x.trade.opened), short(x.last_day), h("span", { class: tone(x.pnl) }, x.pnl == null ? "–" : usdSigned(x.pnl)), x.share == null ? "–" : signed(100 * x.share, 0, "%"), x.reason]) }));
const closed = r => table(dataTable({ head: ["Closed", "Trade", "Contracts", "Days", "Result", "Share", "Why"], right: [2, 3, 4, 5], rows: r.closed.map(t => [day(t.closed), t.title, num(t.contracts), num(t.held), h("span", { class: tone(t.pnl) }, usdSigned(t.pnl)), signed(100 * t.share, 0, "%"), WHY[t.why] || t.reason]) }));

// ---------------------------------------------------------------- the page
export function rival(S) {
  const r = S.rival, Q = S.research?.rival; if (!r) return S.sore ? h("p", { class: "note bad" }, S.sore) : h("p", { class: "empty", role: "status" }, "Loading the challenger…");
  const c = r.race, a = 100 * (c.now.main - 1), b = 100 * (c.now.rival - 1), gap = b - a, on = c.n > 1, m = r.summary, P = Q?.periods[r.level], span = [["model", "2004 to 2010", "Modelled option prices"], ["design", "2011 to 2022", "Real option quotes"], ["unseen", "2023 to 2025", "Real option quotes"], ["y2026", "2026 so far", "Real option quotes, whole year"]];
  return [
    h("div", { class: "head" }, h("div", {}, h("p", { class: "lead" }, c.winner ? "The race is over" : on ? `Challenger against version 2, trading day ${num(c.n)} of ${num(c.length)}` : "A second strategy races against yours"), h("div", { class: "hero" }, c.winner ? (c.winner === "rival" ? "It won" : "It lost") : on ? `${num(Math.abs(gap), 1)} points ${gap >= 0 ? "ahead" : "behind"}` : `Day ${Math.max(c.n, 1)} of ${num(c.length)}`), h("p", {}, "Your account trades version 2. It stays in charge because it held up better on unseen years than the version built to replace it. The challenger trades it with two changes that did better in most past years and worse in 2026. Only new days can tell which is right, so each of them got a practice account of its own. ", c.winner ? `The better return for the risk belongs to ${c.winner === "rival" ? "the challenger, so it should take over your account." : "version 2, so nothing changes."}` : `On ${day(c.ends)} the one with the better return for its risk wins.`)), h("a", { class: "btn", href: "/api/trades.csv?who=rival", download: "challenger.csv" }, "Download trades")),
    h("dl", { class: "tiles" }, tile("Version 2", s1(a), `${usd(r.twin.equity)}, started with ${usd(r.start)}`, tone(+a.toFixed(1))), tile("Challenger", s1(b), `${usd(r.equity)}, started with ${usd(r.start)}`, tone(+b.toFixed(1))), tile("Return for the risk", c.sharpe.rival == null ? "–" : num(c.sharpe.rival, 2), c.sharpe.rival == null ? "Sharpe ratio, from day 21" : `Sharpe ratio; version 2 has ${num(c.sharpe.main, 2)}`), tile("Its trades", num(m.n + r.exits.length), `${num(r.exits.length)} open` + (r.exits.length ? ` (${usdSigned(r.exits.reduce((t, x) => t + (x.pnl || 0), 0))} now)` : "") + (m.n ? `, ${num(m.n)} closed, ${pct(m.win)} winners` : ", none closed"))),
    r.warnings.length ? h("div", { class: "notices", style: { marginTop: "24px" } }, r.warnings.map(w => h("p", { class: "note" }, w))) : null,
    h("section", {}, card(lineChart({ title: "Both practice accounts since the start", sub: "They trade at the same moment, at the same worst quoted prices and at your risk level, so only the rules differ. Your own account is not part of this.", x: c.days, series: [{ name: "Version 2", color: "var(--s1)", values: c.main.map(v => 100 * (v - 1)) }, { name: "Challenger", color: "var(--s2)", values: c.rival.map(v => 100 * (v - 1)) }], fmt: v => signed(v, 1, "%"), tipFmt: v => signed(v, 2, "%"), minSpan: 2, height: 280 }))),
    r.flow && section("What the mixed funds have to do", "Funds that keep 60% in stocks and 40% in bonds must sell what went up and buy what lagged. Each bead is one of 26 such funds, and its wire is how far it lets the mix drift. At the end of the wire it trades and jumps back to 60%. When they are short of stocks, the challenger doubles its calls. From 2023 to 2026 calls bought on such days made 13% on average, and the others lost 1%. In 2026 alone they did no better than the others: −9% against −6%.", flock(r.flow)),
    section("The month in bonds", "Big investors buy long bonds until the last close of the month. So the challenger owns a TLT call for the last three trading days. After months in which stocks were ahead it then turns around and owns a TLT put for one week.", h("div", { class: "stack" }, month(r), r.around && card(around(r.around)))),
    section(r.decided === r.session ? "Its decision" : "What it would do now", r.decided === r.session ? `Made on ${day(r.session, { weekday: "long", month: "short", day: "numeric" })}, right after your account.` : "It decides right after your account, near the close, and never asks.", h("div", { class: "grid3" }, r.entries.map(e => order(e, r)))),
    section("Its open trades", null, r.exits.length ? open(r) : h("p", { class: "empty" }, "None right now.")), r.closed.length ? section("Its closed trades", "Winners: " + Object.entries(ENGINE).filter(([k]) => m[k].n).map(([k, n]) => `${num(m[k].win * m[k].n)} of ${num(m[k].n)} ${n}`).join(", ") + ".", closed(r)) : null,
    Q && section("What both would have done before", "All of these years were known when the challenger was put together, so they prove nothing. They are the reason to give it a try, and 2026 is the reason not to trust it yet.", h("div", { class: "stack" },
      card(columnChart({ title: "Return in each calendar year, standard level", xName: "Year", rows: Q.years.map(y => ({ name: String(y.y), short: "’" + String(y.y).slice(2), bars: [y.v2, y.v4] })), bars: [{ name: "Version 2", color: "var(--s1)" }, { name: "Challenger", color: "var(--s2)" }], height: 290 })),
      table(dataTable({ head: ["", "Version 2, a year", "Challenger, a year", "Worst fall", "Worst fall, challenger", "Sharpe", "Sharpe, challenger"], rows: span.map(([k, n, t]) => [h("span", {}, h("b", {}, n), h("small", { class: "sub" }, t)), s1(P.v2[k].cagr), s1(P.v4[k].cagr), s1(P.v2[k].dd), s1(P.v4[k].dd), num(P.v2[k].sharpe, 2), num(P.v4[k].sharpe, 2)]) })))),
    section("What it does differently", null, table(dataTable({ head: DIFFERENT.head, right: [], rows: DIFFERENT.rows.map(x => [h("b", {}, x[0]), x[1], x[2]]) })))];
}
