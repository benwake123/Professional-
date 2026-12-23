// Small SVG charts. All text is inserted with textContent, never as HTML.
const NS = "http://www.w3.org/2000/svg";

export function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(e.style, v);
    else if (k === "value" || k === "checked") e[k] = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(3).filter(k => k != null && k !== false)); return e;
}

export function s(tag, attrs, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) k === "fill" || k === "stroke" ? e.style.setProperty(k, v) : e.setAttribute(k, v);
  e.append(...kids.flat(3).filter(k => k != null)); return e;
}

// ---------------------------------------------------------------- numbers and dates
const MINUS = "\u2212";
export const num = (x, d = 0) => x == null ? "–" : (x < 0 && Number(Math.abs(x).toFixed(d)) !== 0 ? MINUS : "") + Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
export const signed = (x, d = 0, unit = "") => x == null ? "–" : (Number(Math.abs(x).toFixed(d)) === 0 ? "" : x > 0 ? "+" : MINUS) + num(Math.abs(x), d) + unit;
export const usd = (x, d = 0) => x == null ? "–" : (x < 0 && Number(Math.abs(x).toFixed(d)) !== 0 ? MINUS : "") + "$" + num(Math.abs(x), d);
export const usdSigned = (x, d = 0) => x == null ? "–" : (Number(Math.abs(x).toFixed(d)) === 0 ? "" : x > 0 ? "+" : MINUS) + "$" + num(Math.abs(x), d);
export const usdShort = x => Math.abs(x) >= 1e6 ? usd(x / 1e6, x % 1e6 ? 1 : 0) + "M" : Math.abs(x) >= 1e4 ? usd(x / 1e3, x % 1e3 ? 1 : 0) + "k" : usd(x);
export const pct = (x, d = 0) => x == null ? "–" : num(100 * x, d) + "%";
const asDate = d => new Date(d + "T12:00:00");
export const day = (d, o = { month: "short", day: "numeric", year: "numeric" }) => asDate(d).toLocaleDateString("en-US", o);

function ticks(lo, hi, n) {
  const raw = (hi - lo) / Math.max(n, 1), p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(m => m * p).find(v => v >= raw * .999), out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}
function logTicks(lo, hi) { const out = []; for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++) for (const m of [1, 2, 5]) { const v = m * 10 ** p; if (v >= lo * .999 && v <= hi * 1.001) out.push(v); } return out; }

function dateTicks(x, width) {                             // years for long spans, months for short ones; always lined up with January
  const years = asDate(x.at(-1)).getFullYear() - asDate(x[0]).getFullYear(), byYear = years > 2, out = []; let last = null;
  x.forEach((d, i) => { const t = asDate(d), k = byYear ? t.getFullYear() : t.getFullYear() * 12 + t.getMonth(); if (last !== null && k !== last) out.push([i, byYear ? String(k) : t.toLocaleDateString("en-US", t.getMonth() === 0 ? { month: "short", year: "numeric" } : { month: "short" }), k]); last = k; });
  if (out.length < 2) { const k = Math.max(Math.ceil(x.length / Math.max(Math.floor(width / 72), 1)), 1); return x.map((d, i) => [i, asDate(d).toLocaleDateString("en-US", { month: "short", day: "numeric" })]).filter((_, i) => i % k === 0); }
  const need = out.length / Math.max(Math.floor(width / (byYear ? 52 : 62)), 1), every = byYear ? Math.ceil(need) : [1, 2, 3, 4, 6].find(n => n >= need) || 12; return out.filter(t => t[2] % every === 0);
}

// ---------------------------------------------------------------- frame: title, legend, table view, tooltip, resizing
const key = (c, kind) => h("i", { class: "key " + (kind || ""), style: { background: c } });

function frame({ title, sub, legend, table, label, height, draw }) {
  const plot = h("div", { class: "plot", tabindex: "0", role: "group", "aria-label": label || title }), tip = h("div", { class: "tip", hidden: true }), tableBox = h("div", { class: "scroll", hidden: true });
  const btn = table && h("button", { class: "btn link nowrap", type: "button", "aria-expanded": "false", onclick: () => {
    const open = tableBox.hidden; if (open && !tableBox.firstChild) tableBox.append(dataTable(table()));
    tableBox.hidden = !open; plot.hidden = open; if (leg) leg.hidden = open; btn.textContent = open ? "Show chart" : "Show table"; btn.setAttribute("aria-expanded", String(open)); if (!open) paint(true); } }, "Show table");
  const leg = legend && legend.length > 1 ? h("div", { class: "legend" }, legend.map(l => h("span", {}, key(l.color, l.kind), l.name))) : null;
  const fig = h("figure", { class: "chart" }, h("figcaption", {}, h("div", {}, title && h("h3", {}, title), sub && h("p", {}, sub)), btn), leg, plot, tableBox); let w = 0;
  const show = (x, y, head, rows) => {
    tip.replaceChildren(h("p", {}, head), ...rows.map(r => h("div", {}, r.color && key(r.color), h("b", {}, r.value), h("span", {}, r.name)))); tip.hidden = false;
    const W = plot.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight; tip.style.transform = `translate(${Math.round(Math.max(0, Math.min(x + 14 + tw > W ? x - tw - 14 : x + 14, W - tw)))}px, ${Math.round(Math.max(0, Math.min(y - th / 2, height - th)))}px)`;
  };
  const paint = force => { const W = plot.clientWidth; if (!W || (W === w && !force)) return; w = W; const svg = s("svg", { viewBox: `0 0 ${W} ${height}`, height, "aria-hidden": "true" }); plot.replaceChildren(svg, tip); tip.hidden = true; draw(svg, W, { plot, show, hide: () => { tip.hidden = true; } }); };
  new ResizeObserver(() => paint()).observe(plot); return fig;
}

export function dataTable({ head, rows, right }) {
  const num = i => right ? right.includes(i) : i > 0;
  return h("table", { class: "data" }, h("thead", {}, h("tr", {}, head.map((c, i) => h("th", { class: num(i) ? "r" : null, scope: "col" }, c)))), h("tbody", {}, rows.map(r => h("tr", { class: r.on ? "on" : null }, (r.cells || r).map((c, i) => h("td", { class: num(i) ? "r" : null }, c))))));
}

const line = pts => pts.map((p, i) => (i && pts[i - 1] && p ? "L" : "M") + (p ? p[0].toFixed(1) + " " + p[1].toFixed(1) : "")).filter((x, i) => pts[i]).join("");
const thin = (n, max) => { const k = Math.ceil(n / max), out = []; for (let i = n - 1; i >= 0; i -= k) out.unshift(i); return out; };

// ---------------------------------------------------------------- line chart (time or number on x)
// series: {name, color, values, fill}   ranges: {name, lo, hi, color, opacity}   refs: {value, label}   spans: [{from, to, label}] shaded bands
export function lineChart({ title, sub, label, x, series, ranges = [], refs = [], spans = [], marks = [], height = 260, log = false, fmt = v => num(v), tipFmt, xFmt, xTicks, yMin, yMax, minSpan = 0, endLabels = true, split0 = null, padL = 54, padR }) {
  const dates = typeof x[0] === "string", tf = tipFmt || fmt, xf = xFmt || (dates ? d => day(d) : v => num(v, 2)), all = [...series.flatMap(q => q.values), ...ranges.flatMap(r => [...r.lo, ...r.hi]), ...refs.map(r => r.value)].filter(v => v != null && Number.isFinite(v));
  let lo = yMin ?? Math.min(...all), hi = yMax ?? Math.max(...all); if (hi - lo < minSpan) { const c = (hi + lo) / 2; lo = c - minSpan / 2; hi = c + minSpan / 2; } if (!log) { const pad = (hi - lo || 1) * .05; if (yMin == null) lo -= pad; if (yMax == null) hi += pad; }
  const legend = [...series.map(q => ({ name: q.name, color: q.color })), ...ranges.map(r => ({ name: r.name, color: `color-mix(in srgb, ${r.color} ${Math.round(r.opacity * 220)}%, var(--surface))`, kind: "box" }))];
  return frame({ title, sub, label, height, legend, table: () => ({ head: [dates ? "Date" : "At", ...series.map(q => q.name), ...ranges.flatMap(r => [r.name + ", low", r.name + ", high"])], rows: thin(x.length, 40).map(i => [xf(x[i]), ...series.map(q => q.values[i] == null ? "–" : tf(q.values[i])), ...ranges.flatMap(r => [tf(r.lo[i]), tf(r.hi[i])])]) }),
    draw(svg, W, t) {
      const wide = W > 560, L = wide ? padL : Math.min(padL, 108), T = 14, B = 26, ih = height - T - B, n = x.length, lastOf = q => q.values.findLast(v => v != null);
      const Y = log ? v => T + ih * (1 - Math.log(v / lo) / Math.log(hi / lo)) : v => T + ih * (1 - (v - lo) / (hi - lo)), endY = series.map(q => Y(lastOf(q))).sort((a, b) => a - b), names = endLabels && wide && series.length > 1 && endY.every((v, i) => !i || v - endY[i - 1] >= 15), R = padR != null && wide ? padR : names ? 92 : 14, iw = W - L - R;
      const X = dates ? i => L + iw * i / Math.max(n - 1, 1) : i => L + iw * (x[i] - x[0]) / (x[n - 1] - x[0]), Xv = v => L + iw * (v - x[0]) / (x[n - 1] - x[0]);
      for (const v of log ? logTicks(lo, hi) : ticks(lo, hi, Math.round(ih / 48))) svg.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--grid)" }), s("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, fmt(v)));
      for (const p of spans) { const a = X(Math.max(x.findIndex(d => d >= p.from), 0)), j = p.to ? x.findIndex(d => d > p.to) : -1, z = j < 0 ? W - R : X(j); svg.prepend(s("rect", { x: a, y: T, width: z - a, height: ih, fill: "var(--ink)", opacity: .045 })); if (z - a > 60) svg.append(s("text", { x: a + 6, y: p.top ? T + 14 : T + ih - 7 }, z - a > 170 ? p.label : p.short || p.label)); }
      const xt = xTicks ? xTicks : dates ? dateTicks(x, iw, L) : ticks(x[0], x[n - 1], Math.max(Math.floor(iw / 76), 2)).map(v => [v, num(v)]);
      for (const [i, name] of xt) { const px = dates || xTicks ? X(i) : Xv(i); if (xTicks || (px > L + 8 && px < W - R - 4)) svg.append(s("text", { x: px, y: height - 7, "text-anchor": xTicks && i === n - 1 ? "end" : "middle" }, name)); }
      svg.append(s("line", { x1: L, x2: W - R, y1: T + ih, y2: T + ih, stroke: "var(--axis)" }));
      for (const r of refs) svg.append(s("line", { x1: L, x2: W - R, y1: Y(r.value), y2: Y(r.value), stroke: "var(--ink-2)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }), s("text", { x: r.left ? L + 6 : W - R - 6, y: Y(r.value) + (!r.left && series.length && lastOf(series[0]) > r.value ? 16 : -7), "text-anchor": r.left ? "start" : "end", class: "strong" }, r.label));
      for (const r of ranges) svg.append(s("path", { d: line(r.hi.map((v, i) => [X(i), Y(v)])) + "L" + r.lo.map((v, i) => [X(i), Y(v)]).reverse().map(p => p[0].toFixed(1) + " " + p[1].toFixed(1)).join("L") + "Z", fill: r.color, opacity: r.opacity }));
      for (const m of marks) svg.append(s("line", { x1: Xv(m.at), x2: Xv(m.at), y1: T, y2: T + ih, stroke: "var(--ink-2)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }), s("text", { x: Xv(m.at) + 6, y: T + ih - 8, class: "strong" }, m.label));
      const ends = [];
      for (const q of series) {
        const pts = q.values.map((v, i) => v == null ? null : [X(i), Y(v)]), d = line(pts), good = pts.filter(Boolean);
        if (split0 != null) {                             // profit above zero in one colour, loss below in the other
          const y0 = Y(0), id = "c" + Math.random().toString(36).slice(2); svg.append(s("clipPath", { id: id + "a" }, s("rect", { x: 0, y: 0, width: W, height: y0 })), s("clipPath", { id: id + "b" }, s("rect", { x: 0, y: y0, width: W, height: height - y0 })), s("line", { x1: L, x2: W - R, y1: y0, y2: y0, stroke: "var(--axis)" }));
          for (const [c, col] of [["a", "var(--s1)"], ["b", "var(--neg)"]]) svg.append(s("path", { d: d + `L${good.at(-1)[0]} ${y0}L${good[0][0]} ${y0}Z`, fill: col, opacity: .1, "clip-path": `url(#${id + c})` }), s("path", { d, fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round", "clip-path": `url(#${id + c})` }));
        } else { if (q.fill) svg.append(s("path", { d: d + `L${good.at(-1)[0]} ${q.fill === "top" ? T : T + ih}L${good[0][0]} ${q.fill === "top" ? T : T + ih}Z`, fill: q.color, opacity: .1 })); svg.append(s("path", { d, fill: "none", stroke: q.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" })); ends.push([good.at(-1), q]); }
      }
      for (const [p, q] of ends) { svg.append(s("circle", { cx: p[0], cy: p[1], r: 4, fill: q.color, stroke: "var(--surface)", "stroke-width": 2 })); if (names) svg.append(s("text", { x: p[0] + 9, y: p[1] + 4, class: "strong" }, q.short || q.name)); }
      const cross = s("g", { visibility: "hidden" }, s("line", { y1: T, y2: T + ih, stroke: "var(--axis)" }), series.map(q => s("circle", { r: 4.5, fill: q.color, stroke: "var(--surface)", "stroke-width": 2 }))); svg.append(cross); let at = n - 1;
      const go = i => { at = Math.max(0, Math.min(n - 1, i)); const px = X(at); cross.setAttribute("visibility", "visible"); cross.firstChild.setAttribute("x1", px); cross.firstChild.setAttribute("x2", px); let y0 = 0, k = 0;
        series.forEach((q, j) => { const c = cross.children[j + 1], v = q.values[at]; c.setAttribute("visibility", v == null ? "hidden" : "inherit"); if (v != null) { c.setAttribute("cx", px); c.setAttribute("cy", Y(v)); if (split0 != null) c.style.setProperty("fill", v >= 0 ? "var(--s1)" : "var(--neg)"); y0 += Y(v); k++; } });
        t.show(px, k ? y0 / k : height / 2, xf(x[at], at), [...series.filter(q => q.values[at] != null).map(q => ({ color: split0 != null ? null : q.color, value: tf(q.values[at]), name: q.name })), ...ranges.map(r => ({ color: r.color, value: `${tf(r.lo[at])} to ${tf(r.hi[at])}`, name: r.name })), ...refs.map(r => ({ value: tf(r.value), name: r.name || r.label }))]); };
      const off = () => { cross.setAttribute("visibility", "hidden"); t.hide(); }, near = e => { const px = e.clientX - t.plot.getBoundingClientRect().left; let i = dates ? Math.round((px - L) / iw * (n - 1)) : 0; if (!dates) { let b = 1e9; for (let j = 0; j < n; j++) { const g = Math.abs(X(j) - px); if (g < b) { b = g; i = j; } } } go(i); };
      wire(t.plot, near, off, k => go(at + k));
    } });
}

function wire(plot, move, off, step) {                      // one set of listeners per plot; a repaint replaces them
  plot.onpointermove = move; plot.onpointerdown = move; plot.onpointerleave = off; plot.onblur = off; plot.onfocus = () => { if (plot.matches(":focus-visible")) step(0); };
  plot.onkeydown = e => { const k = { ArrowLeft: -1, ArrowRight: 1, PageUp: -10, PageDown: 10 }[e.key]; if (k) { e.preventDefault(); step(k); } else if (e.key === "Escape") off(); };
}

const topBar = (x, y0, y1, w) => { const up = y1 < y0, r = Math.min(4, w / 2, Math.abs(y1 - y0)), q = up ? r : -r; return `M${x} ${y0}V${y1 + q}Q${x} ${y1} ${x + r} ${y1}H${x + w - r}Q${x + w} ${y1} ${x + w} ${y1 + q}V${y0}Z`; };

// ---------------------------------------------------------------- columns with comparison dots, or grouped columns
// rows: {name, bar | bars[], dots: []}
export function columnChart({ title, sub, label, rows, bars, dots = [], height = 260, fmt = v => num(v) + "%", spans = [], marks = [], xName = "", every = 1 }) {
  const vals = rows.flatMap(r => [...r.bars, ...(r.dots || [])]).filter(v => v != null), lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), pad = (hi - lo) * .06;
  return frame({ title, sub, label, height, legend: [...bars.map(b => ({ ...b, kind: "box" })), ...dots.map(d => ({ ...d, kind: "dot" }))], table: () => ({ head: [xName, ...bars.map(b => b.name), ...dots.map(d => d.name)], rows: rows.map(r => [r.name, ...r.bars.map(fmt), ...(r.dots || []).map(fmt)]) }),
    draw(svg, W, t) {
      const L = 46, R = 8, T = spans.some(p => p.top) ? 30 : 12, B = 26, iw = W - L - R, ih = height - T - B, a = lo - (lo < 0 ? pad : 0), b = hi + pad, Y = v => T + ih * (1 - (v - a) / (b - a)), band = iw / rows.length, gap = 2, bw = Math.min(24, (band * .62 - gap * (bars.length - 1)) / bars.length), y0 = Y(0);
      for (const v of ticks(a, b, Math.round(ih / 46))) svg.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--grid)" }), s("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end" }, fmt(v)));
      for (const p of spans) { const x = L + band * rows.findIndex(r => r.name === p.from), z = p.to ? L + band * (rows.findIndex(r => r.name === p.to) + 1) : W - R; svg.prepend(s("rect", { x, y: p.top ? 2 : T, width: z - x, height: p.top ? ih + T - 2 : ih, fill: "var(--ink)", opacity: .045 })); if (z - x > 60) svg.append(s("text", { x: x + 6, y: p.top ? 17 : T + ih - 7 }, z - x > 170 ? p.label : p.short || p.label)); }
      const skip = Math.max(every, Math.ceil(rows.length / Math.floor(iw / 44))), groups = [];
      rows.forEach((r, i) => { const x0 = L + band * i + (band - bw * bars.length - gap * (bars.length - 1)) / 2, g = s("g", {}); groups.push(g); svg.append(g);
        r.bars.forEach((v, j) => { if (v == null) return; g.append(s("path", { d: Math.abs(Y(v) - y0) < .5 ? `M${x0 + j * (bw + gap)} ${y0 - .5}h${bw}v1h-${bw}Z` : topBar(x0 + j * (bw + gap), y0, Y(v), bw), fill: bars[j].color })); });
        (r.dots || []).forEach((v, j) => { if (v != null) g.append(s("circle", { cx: L + band * (i + .5), cy: Y(v), r: 4.5, fill: dots[j].color, stroke: "var(--surface)", "stroke-width": 2 })); });
        if (i % skip === 0) svg.append(s("text", { x: L + band * (i + .5), y: height - 7, "text-anchor": "middle" }, r.short || r.name)); });
      svg.append(s("line", { x1: L, x2: W - R, y1: y0, y2: y0, stroke: "var(--axis)" })); let at = 0;
      for (const m of marks) { const x = L + band * m.at, left = x > L + iw * .62; svg.append(s("line", { x1: x, x2: x, y1: T, y2: T + ih, stroke: "var(--ink-2)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }), s("text", { x: x + (left ? -7 : 7), y: T + 11, "text-anchor": left ? "end" : "start", class: "strong" }, m.label)); }
      const off = () => { groups.forEach(g => g.removeAttribute("opacity")); t.hide(); }, go = i => { at = Math.max(0, Math.min(rows.length - 1, i)); groups.forEach((g, j) => j === at ? g.removeAttribute("opacity") : g.setAttribute("opacity", .45)); const r = rows[at], top = Math.min(...[...r.bars, ...(r.dots || [])].filter(v => v != null).map(Y)); t.show(L + band * (at + .5) + bw, top + 30, r.name, [...bars.map((q, j) => ({ color: q.color, value: fmt(r.bars[j]), name: q.name })), ...dots.map((q, j) => ({ color: q.color, value: fmt(r.dots[j]), name: q.name }))]); };
      wire(t.plot, e => { const i = Math.floor((e.clientX - t.plot.getBoundingClientRect().left - L) / band); i >= 0 && i < rows.length ? go(i) : off(); }, off, k => go(at + k));
    } });
}

// ---------------------------------------------------------------- lanes: which of a few states applied each day (position, not colour, says which)
export function laneChart({ title, sub, label, x, values, lanes, padL = 128, padR = 14, height = 24 * lanes.length + 30 }) {
  const runs = []; values.forEach((v, i) => { const r = runs.at(-1); r && r.v === v ? r.b = i : runs.push({ v, a: i, b: i }); });
  return frame({ title, sub, label, height, table: () => ({ head: ["From", "To", "State"], right: [], rows: runs.slice().reverse().map(r => [day(x[r.a]), day(x[r.b]), lanes.find(l => l.key === r.v).name]) }),
    draw(svg, W, t) {
      const L = W > 560 ? padL : 108, R = padR, iw = W - L - R, n = x.length, X = i => L + iw * i / n, H = 24;
      lanes.forEach((l, j) => svg.append(s("line", { x1: L, x2: W - R, y1: H * j + 14, y2: H * j + 14, stroke: "var(--grid)" }), s("text", { x: L - 10, y: H * j + 18, "text-anchor": "end" }, l.name)));
      for (const r of runs) svg.append(s("rect", { x: X(r.a), y: H * lanes.findIndex(l => l.key === r.v) + 9, width: Math.max(X(r.b + 1) - X(r.a) - .5, 2), height: 10, rx: 2, fill: lanes.find(l => l.key === r.v).muted ? "var(--axis)" : "var(--s1)" }));
      for (const [i, name] of dateTicks(x, iw)) if (X(i) < W - R - 10) svg.append(s("text", { x: X(i), y: height - 5, "text-anchor": "middle" }, name));
      const c = s("line", { y1: 2, y2: H * lanes.length, stroke: "var(--axis)", visibility: "hidden" }); svg.append(c); let at = n - 1;
      const off = () => { c.setAttribute("visibility", "hidden"); t.hide(); }, go = i => { at = Math.max(0, Math.min(n - 1, i)); const px = X(at + .5); c.setAttribute("x1", px); c.setAttribute("x2", px); c.setAttribute("visibility", "visible"); const j = lanes.findIndex(l => l.key === values[at]); t.show(px, H * j + 14, day(x[at]), [{ value: lanes[j].name, name: "" }]); };
      wire(t.plot, e => go(Math.floor((e.clientX - t.plot.getBoundingClientRect().left - L) / iw * n)), off, k => go(at + k));
    } });
}

// ---------------------------------------------------------------- dots on one scale, one row per group
export function dotChart({ title, sub, label, groups, ref, height = 30 * groups.length + 34, fmt = v => num(v, 2), lo = 0, hi }) {
  const all = groups.flatMap(g => g.dots.map(d => ({ ...d, group: g.name }))), top = hi ?? Math.max(ref?.value ?? 0, ...all.map(d => d.value)) * 1.12;
  return frame({ title, sub, label, height, table: () => ({ head: ["Setting", "Value", title], right: [2], rows: [...(ref ? [{ on: true, cells: [ref.name, "", fmt(ref.value)] }] : []), ...all.map(d => [d.group, d.name, fmt(d.value)])] }),
    draw(svg, W, t) {
      const L = W > 560 ? 150 : 112, R = 18, iw = W - L - R, X = v => L + iw * (v - lo) / (top - lo), H = 30, y = j => 22 + H * j;
      for (const v of ticks(lo, top, Math.floor(iw / 80))) svg.append(s("line", { x1: X(v), x2: X(v), y1: 12, y2: y(groups.length - 1) + 14, stroke: "var(--grid)" }), s("text", { x: X(v), y: height - 5, "text-anchor": "middle" }, fmt(v)));
      if (ref) svg.append(s("line", { x1: X(ref.value), x2: X(ref.value), y1: 6, y2: y(groups.length - 1) + 14, stroke: "var(--ink-2)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }), s("text", { x: X(ref.value) + 6, y: 10, class: "strong" }, ref.label));
      groups.forEach((g, j) => { svg.append(s("text", { x: L - 12, y: y(j) + 4, "text-anchor": "end" }, g.name)); g.dots.forEach(d => svg.append(s("circle", { cx: X(d.value), cy: y(j), r: 5, fill: "var(--s1)", stroke: "var(--surface)", "stroke-width": 2 }))); }); const ring = s("circle", { r: 8, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5, visibility: "hidden" }); svg.append(ring); let at = 0;
      const pos = d => [X(d.value), y(groups.findIndex(g => g.name === d.group))], off = () => { ring.setAttribute("visibility", "hidden"); t.hide(); }, go = i => { at = (i + all.length) % all.length; const [px, py] = pos(all[at]); ring.setAttribute("cx", px); ring.setAttribute("cy", py); ring.setAttribute("visibility", "visible"); t.show(px, py, `${all[at].group}: ${all[at].name}`, [{ value: fmt(all[at].value), name: title }]); };
      wire(t.plot, e => { const b = t.plot.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top; let k = -1, best = 30 ** 2; all.forEach((d, i) => { const [px, py] = pos(d), g = (px - mx) ** 2 + (py - my) ** 2; if (g < best) { best = g; k = i; } }); k < 0 ? off() : go(k); }, off, k => go(at + k));
    } });
}
