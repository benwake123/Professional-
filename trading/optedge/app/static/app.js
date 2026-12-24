// The page: navigation, the live stage, your trades and the settings. The pages about the research are in pages.js.
import { Live, deal } from "./live.js";
import { height } from "./scenes.js";
import { h, num, signed, usd, usdSigned, pct, day, lineChart, dataTable } from "./charts.js";
import { tile, fact, seg, fold, verdict, section, card, table, plural } from "./parts.js";
import { record, odds, how, LEVELS } from "./pages.js";
import { rival } from "./rival.js";

const S = { plan: null, mind: null, settings: null, log: [], trades: null, research: null, rival: null, sore: null, trouble: null, off: false, sym: "SPY", level: "standard", era: "unseen", edge: "full" };
const main = document.getElementById("main"), dialog = document.getElementById("dialog"), meta = name => document.querySelector(`meta[name=${name}]`).content, TOKEN = meta("token"), RUN = meta("run"), FEE = .0005;

// ---------------------------------------------------------------- talking to the program
async function api(path, body) {
  let r; try { r = await fetch("/api/" + path, body ? { method: "POST", headers: { "Content-Type": "application/json", "X-Optedge-Token": TOKEN }, body: JSON.stringify(body) } : {}); }
  catch { throw new Error("The program is not running. Start it again, and this page reconnects by itself."); }
  const d = await r.json().catch(() => ({})); if (!r.ok) throw new Error(d.error || (r.status === 422 ? "One of the values is not valid." : "Something went wrong. Reload the page and try again.")); return d;
}
let toastTimer; function toast(text, watch) {
  const t = document.getElementById("toast"); t.replaceChildren(h("span", {}, text), ...(watch && page() !== "live" ? [h("a", { href: "#live" }, "Watch")] : [])); t.classList.add("on"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("on"), watch ? 9000 : 5200);
}
/** Do something, say so, and then show the new state. */
async function act(run, done) { try { const r = await run(); if (done) toast(done); refresh(); return r; } catch (e) { toast(e.message); throw e; } }
async function refresh(force) {
  try { const p = await api("plan" + (force ? "?force=true" : "")); S.settings = p.settings; S.log = p.log; S.plan = p; S.trouble = null; live.feed("plan", { plan: p }); } catch (e) { S.trouble = e.message; S.settings = await api("settings").catch(() => S.settings); }
  S.trades = await api("trades").catch(() => S.trades); draw();
}

async function loadRival() { try { S.rival = await api("rival"); S.sore = null; } catch (e) { S.sore = e.message; } if (page() === "rival") draw(); }

const live = window.optedge = new Live({ api }), events = new EventSource("/api/live"); let lost, later;
const soon = () => { clearTimeout(later); later = setTimeout(() => { if (["live", "trades"].includes(page())) draw(); else who(); }, 60); };
const on = (kind, then) => events.addEventListener(kind, e => { const d = JSON.parse(e.data); live.feed(kind, d); then?.(d); });
events.addEventListener("hello", e => { if (JSON.parse(e.data) !== RUN) location.reload(); });                       // the program was restarted: this page's token is no longer valid
events.onopen = () => { clearTimeout(lost); lost = null; if (S.off) { S.off = false; draw(); } }; events.onerror = () => { lost ||= setTimeout(() => { S.off = true; draw(); }, 5000); };
on("stage"); on("sending"); on("order"); on("decision", () => toast("Time to decide. Watch the live page.", true)); on("mind", d => { S.mind = d; soon(); }); on("trouble", d => { S.trouble = d.text; soon(); });
on("plan", async d => { S.plan = d.plan; S.trouble = null; soon(); try { [S.trades, S.log, S.settings] = await Promise.all([api("trades"), api("log"), api("settings")]); soon(); } catch { /* the next plan brings them */ } });
on("entered", d => toast(`Trade entered: ${d.trade.contracts} × ${deal({ trade: d.trade }).name}`, true)); on("closed", d => toast(`Trade closed: ${deal({ trade: d.trade }).name}, ${usdSigned(d.trade.pnl)}`, true)); on("missed", d => toast(`No ${d.sym} trade: ${d.reason}`));
events.addEventListener("rival", () => { if (page() === "rival") loadRival(); });

// ---------------------------------------------------------------- words
const NY = { timeZone: "America/New_York" }, clock = iso => new Date(iso).toLocaleTimeString("en-US", { ...NY, hour: "numeric", minute: "2-digit" }), weekday = iso => new Date(iso).toLocaleDateString("en-US", { ...NY, weekday: "long", month: "short", day: "numeric" }), short = d => day(d, { month: "short", day: "numeric" });
const mine = iso => { const a = clock(iso), b = new Date(iso).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" }); return a === b ? a : `${a} New York time (${b} yours)`; }, until = iso => { const m = Math.max(0, Math.round((new Date(iso) - Date.now()) / 6e4)); return m < 60 ? `${m} min` : m < 2880 ? `${Math.floor(m / 60)} h${m % 60 && m < 600 ? ` ${m % 60} min` : ""}` : `${Math.round(m / 1440)} days`; };
const price = net => `${net > 0 ? "pay" : "receive"} $${num(Math.abs(net), 2)}`, was = net => `${net > 0 ? "paid" : "received"} $${num(Math.abs(net), 2)} per share`, of = e => e === "calls" ? "the premium" : "the credit", tone = v => v > 0 ? "up" : v < 0 ? "down" : null, contract = g => `${short(g.expiry)} $${g.strike} ${g.right > 0 ? "call" : "put"}`, alpaca = () => S.plan?.account === "alpaca", shut = () => S.plan?.phase === "closed";

// ---------------------------------------------------------------- live
function livePage() {
  const p = S.plan; if (!p) return [notices(), !S.trouble && h("p", { class: "empty", role: "status" }, "Loading prices and training the models. This takes about ten seconds.")];
  const due = p.exits.some(x => x.action === "EXIT"); return [notices(), money(p), due && holdings(p), decisions(p), !due && holdings(p), numbers(), activity()];
}
function notices() {
  const p = S.plan, out = []; if (S.off) out.push(["The program is not running, so nothing on this page is current. Start it again, and the page reconnects by itself.", 1]); else if (S.trouble) out.push([`${S.trouble} It keeps trying.`, 1]);
  for (const w of p?.warnings || []) out.push([w]); if (p && !p.auto) out.push([["Automatic trading is off. ", h("a", { href: "#settings" }, "Turn it on in Settings"), " and it enters and exits by itself."]]);
  return out.length ? h("div", { class: "notices" }, out.map(([t, bad]) => h("p", { class: "note" + (bad ? " bad" : "") }, t))) : null;
}
function money(p) {
  const open = p.exits.map(x => x.trade), tied = e => open.filter(t => t.engine === e).reduce((a, t) => a + 100 * t.contracts * t.maxloss, 0), sum = p.exits.reduce((a, x) => a + (x.pnl || 0), 0), base = S.trades?.start ?? S.trades?.equity[0]?.v, use = e => tied(e) ? `${pct(tied(e) / p.equity)} of the account, at most ${pct(p.caps[e] / p.equity)}` : `at most ${pct(p.caps[e] / p.equity)} of the account`;
  return h("dl", { class: "tiles" }, tile("Account value", usd(p.equity), base ? `${signed(100 * (p.equity / base - 1), 1, "%")} since the start` : null), tile("Open trades", open.length ? usdSigned(sum) : "None", open.length ? `${plural(open.length, "trade")}, if closed now` : null, tone(sum)), tile("In calls", usd(tied("calls")), use("calls")), tile("In put spreads", usd(tied("spreads")), use("spreads")), tile("Automatic trading", p.auto ? "On" : "Off", p.auto ? `next look ${new Date(p.next_decision).toLocaleDateString("en-US", { ...NY, weekday: "short" })} ${clock(p.next_decision)}` : "nothing is traded"));
}

// one decision per ETF
function decisions(p) {
  const text = shut() ? `Made on the prices of the close. The next one comes on ${weekday(p.next_decision)} at ${mine(p.next_decision)}${p.early_close ? ", because the market closes early" : ""}.` : p.phase === "decide" ? "This is the decision window, the last half hour of trading." : `Made at ${mine(p.next_decision)}, in ${until(p.next_decision)}. Until then it can still change with every price.`;
  return h("section", {}, h("div", { class: "between" }, h("div", {}, h("h2", {}, shut() ? `Decision of ${day(p.session, { weekday: "long", month: "short", day: "numeric" })}` : "Today’s decision"), h("p", { class: "muted" }, text)), h("button", { class: "btn", type: "button", onclick: e => { e.target.disabled = true; refresh(true); } }, "Refresh prices")), h("div", { class: "grid2" }, p.entries.map(decision)));
}
const scale = v => h("div", { class: "scale", role: "img", "aria-label": `Score ${v.toFixed(2)} on a scale from 0 to 1. Calls start at 0.50.` }, h("div", { class: "bar" }, h("i"), h("i"), h("i"), h("i"), h("b", { style: { left: 100 * v + "%" } })), h("div", { class: "marks" }, ["Put spread", "Call", "Twice", "Triple"].map(t => h("span", {}, t))));
function decision(e) {
  const p = S.plan, k = e.ticket, [kind, word] = { ENTER: ["enter", p.auto && !shut() ? `Enters at ${clock(p.next_decision)}` : "Enter"], NONE: ["none", "No new trade"], DONE: ["done", "Trade is on"], WAIT: ["wait", e.blind ? "Waiting for quotes" : "No trade"], TOO_SMALL: ["none", "Account too small"], SENDING: ["wait", "Order is out"] }[e.action], on = p.exits.find(x => x.today && x.trade.sym === e.sym)?.trade, view = S.mind?.etf[e.sym];
  return h("article", { class: "card order" }, h("header", {}, h("div", {}, h("strong", {}, e.sym), view && h("span", { class: "muted" }, ` ${num(view.close, 2)}, ${signed(100 * view.change, 1, "%")}`)), verdict(kind, word)), scale(e.score), h("p", {}, e.say), e.reason !== e.say && h("p", { class: e.action === "DONE" ? "muted" : null }, e.action === "DONE" && on ? `It opened ${on.contracts} × ${deal({ trade: on }).name} and ${was(on.net)}.` : e.reason), k && ticket(k, e));
}
function ticket(k, e) {
  const d = deal(k), n = d.contracts, calls = k.engine === "calls", ready = e.action === "ENTER", auto = S.plan.auto, blocked = alpaca() && shut();
  return [h("table", { class: "legs" }, h("thead", {}, h("tr", {}, ["Order", "Contract", "Bid", "Ask"].map((t, i) => h("th", { scope: "col", class: i > 1 ? "r" : null }, t)))), h("tbody", {}, k.legs.map(g => h("tr", {}, h("td", { class: "nowrap" }, `${g.side > 0 ? "Buy" : "Sell"} ${n * g.qty}`), h("td", {}, `${k.sym} ${contract(g)}`), h("td", { class: "r" }, num(g.bid, 2)), h("td", { class: "r" }, num(g.ask, 2)))))),
    h("dl", { class: "facts" }, fact("Limit price", price(k.mid).replace(/^./, c => c.toUpperCase()), `per share, ${usd(Math.abs(100 * n * k.mid))} in all, no worse than $${num(Math.abs(k.worst), 2)}`), fact("Chance of profit", pct(k.odds?.p_win), k.odds && `after ${num(k.odds.days)} similar days, average ${signed(100 * k.odds.expected, 0, "%")} of ${of(k.engine)}`), fact("Take profit", usdSigned(d.up), calls ? `+${pct(k.target)} of the premium` : `${pct(k.target)} of the credit kept`), fact("Stop", usdSigned(-d.down), calls ? `−${pct(k.stop)} of the premium` : `a loss of ${num(k.stop)} times the credit or more, as it is checked once a day`), fact("Out by", day(k.last_day, { weekday: "short", month: "short", day: "numeric" }), calls ? `after ${plural(k.sessions, "trading day")}` : "the day it expires"), fact("Worst case", usdSigned(-100 * n * k.maxloss), calls ? "the whole premium, if a gap jumps over the stop" : `${pct(100 * n * k.maxloss / S.plan.equity, 1)} of the account, if ${k.sym} drops below ${k.legs[1].strike}`)),
    ready && h("div", { class: "do" }, h("button", { class: "btn" + (auto ? "" : " main"), type: "button", disabled: blocked, onclick: () => openTrade(k) }, auto && !shut() ? "Enter now instead" : "Enter this trade"), h("span", { class: "muted small" }, blocked ? "Alpaca can fill it once the market opens at 9:30 am." : auto && !shut() ? "You do not have to: it places this by itself." : shut() ? "Booked at the closing quotes." : "The tests traded near the close."))];
}

// open trades
function holdings(p) { return section("Open trades", p.exits.length ? "Each one is checked once a day near the close and leaves at its take profit, its stop or its time limit." + (p.asleep ? " Option quotes are switched off until the market opens, so these values come from the last trade of each option." : shut() ? "" : " Option prices here are 15 minutes old" + (alpaca() ? ", so Alpaca can show a slightly different result." : ".")) : null, p.exits.length ? card(p.exits.map(holding)) : h("p", { class: "empty" }, "None right now. The next decision may open one.")); }
function holding(x) {
  const t = x.trade, d = deal({ trade: t, odds: x.odds }), closing = t.status === "closing", exit = x.action === "EXIT", blocked = alpaca() && shut();
  return h("article", { class: "pos" }, h("div", { class: "top3" }, h("div", {}, h("h3", {}, d.name), h("p", { class: "muted small" }, `${plural(t.contracts, "contract")}, opened ${short(t.opened)}, ${was(t.net)}, expires ${short(t.expiry)}`)), closing ? verdict("wait", "Closing") : exit ? verdict("exit", S.plan.auto ? "Closes at the next look" : "Close it") : verdict("hold", "Hold"), h("div", { class: "pl " + (tone(x.pnl) || "") }, x.pnl == null ? "No quote" : usdSigned(x.pnl), h("small", {}, x.share == null ? "" : `${signed(100 * x.share, 0, "%")} of ${of(t.engine)}${x.value?.estimated ? ", estimated" : ""}`))), rail(x, d),
    h("div", { class: "between low" }, h("p", { class: "small" }, x.reason, x.odds && h("span", { class: "muted" }, ` From here it made money after ${pct(x.odds.p_win)} of similar days.`)), !closing && h("div", { class: "do" }, !alpaca() && h("button", { class: "btn link", type: "button", onclick: () => removeTrade(t) }, "Remove"), h("button", { class: "btn" + (exit && !S.plan.auto ? " main" : ""), type: "button", disabled: blocked, onclick: () => closeTrade(x) }, "Close now"))));
}
function rail(x, d) {                                          // where the trade stands between its stop and its take profit
  const at = x.share == null ? null : 50 + 50 * Math.max(-1, Math.min(1, height(x.share, x.target, x.stop)));
  return h("div", { class: "rail", role: "img", "aria-label": at == null ? "No quote" : `${Math.round(Math.abs(2 * at - 100))}% of the way from the entry to the ${at >= 50 ? "take profit" : "stop"}` }, h("div", { class: "bar" }, at != null && [h("i", { class: at >= 50 ? "up" : "down", style: { left: Math.min(at, 50) + "%", width: Math.abs(at - 50) + "%" } }), h("b", { style: { left: at + "%" } })], h("u")), h("div", { class: "marks" }, h("span", {}, `Stop ${usdSigned(-d.down)}`), h("span", {}, "Entry"), h("span", {}, `Take profit ${usdSigned(d.up)}`)));
}

// the same numbers as on the stage, as text
function numbers() {
  const v = S.mind?.etf[S.sym]; if (!v) return null; const top = [...v.why].sort((a, b) => Math.abs(b.push) - Math.abs(a.push)), most = Math.abs(top[0].push) || 1, pull = w => h("div", { class: "pull", role: "img", "aria-label": `${num(Math.abs(w.push), 2)} towards ${w.push > 0 ? "calls" : "put spreads"}` }, h("i", { class: w.push > 0 ? "c" : "p", style: { width: 50 * Math.abs(w.push) / most + "%" } })), odd = w => Math.abs(w.odd) < .5 ? "about normal" : `${num(Math.abs(w.odd), 1)} sd ${w.odd > 0 ? "high" : "low"}`;
  return section("The numbers behind the picture", "What went into the score. A pull says how far a reading moved the five votes, compared with a day on which it had been normal.", h("div", { class: "controls" }, seg(S.sym, [["SPY", "SPY"], ["QQQ", "QQQ"]], k => { S.sym = k; draw(); }, "ETF"), h("span", { class: "muted" }, `Score ${v.score.toFixed(2)}, from models trained on ${num(v.models.rows)} days.`)),
    h("div", { class: "grid2" }, card(h("h3", {}, "The five votes"), h("dl", { class: "votes" }, v.votes.map(m => h("div", {}, h("dt", {}, m.name), h("dd", {}, h("span", { class: "vote", "aria-hidden": "true" }, h("i", { class: m.value >= .5 ? "c" : "p", style: { width: 100 * m.value + "%" } })), h("b", {}, m.value.toFixed(2)))))), h("p", { class: "foot" }, `0.80 means: better for calls than 80% of the last three years. The score is their average, ranked the same way: ${pct(1 - v.score)} of those days looked better than this one.`)),
      card(h("h3", {}, "The strongest pulls"), h("div", { class: "pulls" }, h("div", { class: "ends" }, h("span"), h("span", {}, "Put spreads"), h("span", {}, "Calls")), top.slice(0, 8).map(w => h("div", {}, h("span", {}, w.label, h("small", {}, w.text)), pull(w)))))),
    fold("readings", "All 43 readings", () => table(dataTable({ head: ["Group", "Reading", "Now", "Compared with normal", "Pull towards calls"], right: [2, 3, 4], rows: v.why.map(w => [w.group, w.label, w.text, odd(w), signed(w.push, 2)]) }))));
}
const activity = () => S.log.length ? section("What it did", null, h("ul", { class: "log" }, S.log.slice(0, 14).map(l => h("li", {}, h("time", {}, new Date(l.at).toLocaleString("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })), h("span", { class: l.level === "error" ? "down" : null }, l.text))))) : null;

// ---------------------------------------------------------------- dialogs
function ask(title, body, action, run) {
  const err = h("p", { class: "down", role: "alert", hidden: true }), ok = h("button", { class: "btn main", type: "submit" }, action);
  dialog.replaceChildren(h("form", { onsubmit: async e => { e.preventDefault(); ok.disabled = true; try { await run(new FormData(e.target)); dialog.close(); } catch (x) { err.textContent = x.message; err.hidden = false; ok.disabled = false; } } }, h("h2", {}, title), body, err, h("div", { class: "do" }, h("button", { class: "btn", type: "button", onclick: () => dialog.close() }, "Cancel"), ok))); dialog.showModal();
}
const paid = (net, label, a, b) => h("div", { class: "row" }, h("label", { class: "field" }, label, h("select", { name: "dir" }, h("option", { value: "pay", selected: net > 0 }, a), h("option", { value: "get", selected: net <= 0 }, b))), h("label", { class: "field" }, "Per share", h("input", { type: "number", name: "net", step: "0.01", min: "0", required: true, value: Math.abs(net).toFixed(2) }))), net = f => (f.get("dir") === "pay" ? 1 : -1) * Number(f.get("net"));
function openTrade(k) {
  const real = alpaca(); ask(real ? "Send this order to Alpaca paper?" : "Enter this trade?", [h("p", { class: "muted" }, k.legs.map(g => `${g.side > 0 ? "Buy" : "Sell"} ${k.sym} ${contract(g)}`).join(", ") + "."), h("label", { class: "field" }, "Contracts", h("input", { type: "number", name: "n", min: "1", max: "10000", step: "1", required: true, value: String(k.contracts) }), h("span", {}, `Each one puts ${usd(k.one)} at risk.`)), real ? h("p", { class: "muted small" }, "It asks for the middle price first, then for the worst quoted price, then for a little more, all within about a minute. It is filled at the real market price. If nobody takes it, there is no trade.") : [paid(k.worst, "I paid or received", "I paid", "I received"), h("p", { class: "muted small" }, "Filled in with the worst quoted price, which is what the tests assume. Change it if you got a different one.")]], real ? "Send order" : "Enter trade",
    f => act(() => api("enter", { ticket: k.id, contracts: Number(f.get("n")), price: real ? null : net(f) }), real ? "Order sent. It can take a few minutes to fill." : null));
}
function closeTrade(x) {
  const t = x.trade, real = alpaca(), v = x.value ? x.value.sell + FEE * t.legs.reduce((a, g) => a + g.qty, 0) : 0; ask(`Close ${deal({ trade: t }).name}?`, [x.action !== "EXIT" && h("p", { class: "note" }, "By its own rules it would still hold. Closing early is your call."), real ? h("p", { class: "muted" }, "Everything is closed in one order, starting at the middle price.") : [paid(-v, "To close, I", "paid", "received"), h("p", { class: "muted small" }, x.value ? "Filled in with the worst quoted price." : "There is no quote right now, so enter what you got.")]], "Close trade", f => act(() => api("exit", { id: t.id, price: real ? null : -net(f) }), real ? "Closing order sent." : null));
}
const removeTrade = t => ask("Remove this trade?", h("p", { class: "muted" }, "Only for a trade that was entered by mistake. It will not count in your results."), "Remove", () => act(() => api("void", { id: t.id }), "Trade removed."));

// ---------------------------------------------------------------- trades
const WHY = { target: "Took profit", stop: "Stop", time: "Time limit", expired: "Expired worthless", you: "By you", outside: "Outside the app" };
function tradesPage() {
  const T = S.trades, p = S.plan; if (!T || !p) return S.trouble ? notices() : h("p", { class: "empty", role: "status" }, "Loading…"); const m = T.summary, base = T.start ?? T.equity[0]?.v, gain = base ? p.equity / base - 1 : 0, eq = T.equity, side = (k, test) => m[k].n ? `${pct(m[k].win)} of ${num(m[k].n)}` : "None yet", K = S.research?.kinds;
  return [h("div", { class: "head" }, h("div", {}, h("p", { class: "lead" }, alpaca() ? "Alpaca paper account" : "Built-in practice account"), h("div", { class: "hero" }, usd(p.equity)), h("p", {}, base && Math.abs(gain) > 5e-5 ? `${signed(100 * gain, 1, "%")} since it started with ${usd(base)}.` : "No results yet.")), h("a", { class: "btn", href: "/api/trades.csv", download: "trades.csv" }, "Download trades")),
    m.n ? h("dl", { class: "tiles" }, tile("Closed trades", num(m.n)), tile("Total profit", usdSigned(m.pnl), null, tone(m.pnl)), tile("Winners", pct(m.win), "about 64% in the tests"), tile("Winning calls", side("calls"), K && `${num(K.calls.win)}% in the tests`), tile("Winning put spreads", side("spreads"), K && `${num(K.spreads.win)}% in the tests`)) : null,
    eq.length > 1 && h("section", {}, card(lineChart({ title: "Account value", x: eq.map(e => e.d), series: [{ name: "Account", color: "var(--s1)", values: eq.map(e => e.v), fill: "bottom" }], refs: base ? [{ value: base, label: `Start ${usd(base)}` }] : [], fmt: v => usd(v), minSpan: base * .02, height: 280, padL: 64 }))),
    p.exits.length ? holdings(p) : null,
    section("Closed trades", null, m.n ? table(dataTable({ head: ["Closed", "Trade", "Score", "Contracts", "Days", "Result", "Share", "Why"], right: [2, 3, 4, 5, 6], rows: T.closed.map(t => [day(t.closed), t.title, t.score == null ? "–" : t.score.toFixed(2), num(t.contracts), num(t.held), h("span", { class: tone(t.pnl) }, usdSigned(t.pnl)), h("span", { title: `of ${of(t.engine)}` }, signed(100 * t.share, 0, "%")), WHY[t.why] || t.reason]) })) : h("p", { class: "empty" }, p.exits.length ? "None yet. The first result comes when an open trade is closed." : "None yet.")), activity()];
}

// ---------------------------------------------------------------- settings
const useLevel = k => act(() => api("settings", { level: k }), `Risk level is now ${LEVELS.find(l => l[0] === k)[1].toLowerCase()}. It applies to new trades.`).catch(() => {});
function settingsPage() {
  const c = S.settings, p = S.plan; if (!c) return S.trouble ? notices() : h("p", { class: "empty", role: "status" }, "Loading…"); const real = c.account === "alpaca", had = S.trades && (S.trades.closed.length || p?.exits.length), R = S.research;
  const flip = (name, on, title, text, said) => h("label", { class: "switch" }, h("input", { type: "checkbox", role: "switch", checked: on, onchange: e => { const v = e.target.checked; act(() => api("settings", { [name]: name === "min_hold" ? (v ? 3 : 1) : v }), said[+!v]).catch(draw); } }), h("span", {}, h("b", {}, title), h("p", { class: "muted" }, text)));
  const level = ([k, name]) => { const o = R?.odds[k], l = c.levels.find(x => x.key === k), used = c.level === k; return h("article", { class: "card level" + (used ? " used" : "") }, h("div", { class: "between" }, h("h3", {}, name), used ? verdict("done", "In use") : h("button", { class: "btn", type: "button", onclick: () => useLevel(k) }, "Use")), h("p", { class: "muted small" }, `${pct(l.call, 2)} of the account per call, up to three times that on strong days. ${pct(l.spread)} margin per put spread.`), o && h("dl", { class: "lines" }, [["Typical year in the tests", signed(o.full.p50, 0, "%")], ["If only half the edge continues", signed(o.half.p50, 0, "%")], ["Worst fall, 2023 to 2026", num(R.periods.both[k].dd, 0) + "%"], ["Chance to double in a year", num(o.full.double, 0) + "%"], ["Chance to fall by half in a year", o.full.dd50 < 1 ? "under 1%" : num(o.full.dd50, 0) + "%"]].map(([a, b]) => h("div", {}, h("dt", {}, a), h("dd", {}, b))))); };
  const builtin = h("div", { class: "card stack" }, h("div", { class: "between" }, h("h3", {}, "Built-in practice account"), real ? h("button", { class: "btn", type: "button", onclick: () => act(() => api("settings", { account: "builtin" }), "Now using the built-in account.").catch(() => {}) }, "Use this one") : verdict("done", "In use")), h("p", { class: "muted" }, "Fake money, live option quotes, no sign-up. Every trade is booked at the worst quoted price, as in the tests."),
    h("form", { class: "do bottom", onsubmit: e => { e.preventDefault(); const v = Number(new FormData(e.target).get("start")); if (had && !real) ask("Start over?", h("p", { class: "muted" }, `The account begins again with ${usd(v)}. Old trades stay in the file but no longer count.`), "Start over", () => act(() => api("reset", { start: v }), "Account restarted.")); else act(() => api("reset", { start: v }), "Starting balance saved.").catch(() => {}); } }, h("label", { class: "field grow" }, "Starting balance, $", h("input", { type: "number", name: "start", min: "1000", step: "1000", required: true, value: String(c.start) })), h("button", { class: "btn", type: "submit" }, had && !real ? "Start over" : "Save")), h("p", { class: "muted small" }, "Below about $10,000 it cannot take the right sizes."));
  const broker = h("div", { class: "card stack" }, h("div", { class: "between" }, h("h3", {}, "Alpaca paper account"), c.alpaca ? real ? verdict("done", "In use") : h("button", { class: "btn", type: "button", onclick: () => act(() => api("settings", { account: "alpaca" }), "Now using Alpaca.").catch(() => {}) }, "Use this one") : null), c.alpaca ? [h("p", { class: "muted" }, "Connected. Orders go to your paper account as real option orders with fake money."), h("div", {}, h("button", { class: "btn", type: "button", onclick: () => ask("Disconnect Alpaca?", h("p", { class: "muted" }, "The saved keys are deleted from this computer. Open positions stay at Alpaca."), "Disconnect", () => act(() => api("disconnect", {}), "Disconnected.")) }, "Disconnect"))] : [h("p", { class: "muted" }, "A free practice account at alpaca.markets. Choose Paper, generate API keys and paste them here. Keys for real money are refused: this program only talks to the paper address."),
    h("form", { class: "stack tight", onsubmit: e => { e.preventDefault(); const f = new FormData(e.target), b = e.target.querySelector("button"); b.disabled = true; act(() => api("connect", { key: f.get("key"), secret: f.get("secret") }), "Connected. Trades now go to your Alpaca paper account.").catch(() => { b.disabled = false; }); } }, h("label", { class: "field" }, "API key ID", h("input", { type: "text", name: "key", autocomplete: "off", spellcheck: "false", required: true })), h("label", { class: "field" }, "Secret key", h("input", { type: "password", name: "secret", autocomplete: "off", required: true }), h("span", {}, "Saved only on this computer, in a file only you can read.")), h("div", {}, h("button", { class: "btn main", type: "submit" }, "Connect")))]);
  return [h("div", { class: "head" }, h("h1", {}, "Settings")), notices(), card(flip("auto", c.auto, "Trade automatically", `Every trading day at 3:45 pm New York time it closes what is due and opens what the filter wants, in the ${real ? "Alpaca paper account" : "built-in account"}, without asking. The program has to be running and the computer awake.`, ["Automatic trading is on.", "Automatic trading is off."])),
    section("How much to risk", "More risk raises the typical year and, much faster, the chance of a deep fall. Changes apply to new trades.", h("div", { class: "grid3" }, LEVELS.map(level))),
    section("Where trades go", null, h("div", { class: "grid2" }, builtin, broker)),
    section("When to take a profit", null, card(flip("min_hold", c.min_hold === 3, "Hold winners for at least three days", "As tested, a profit is taken as soon as it is there, sometimes after one day. With this on, it waits until the third day. In the tests that earned less: 61% a year instead of 68%, and the worst fall was 60% instead of 40%.", ["Winners are now held for at least three days.", "Profits are taken as soon as they are there."])))];
}

// ---------------------------------------------------------------- shell
const PAGES = { live: ["Live", livePage], trades: ["Trades", tradesPage], rival: ["Challenger", () => rival(S)], record: ["Track record", () => record(S, draw)], odds: ["Odds", () => odds(S, draw, useLevel)], how: ["How it works", () => how(S)], settings: ["Settings", settingsPage] }, page = () => PAGES[location.hash.slice(1)] ? location.hash.slice(1) : "live"; let shown;
function who() { const p = S.plan; if (p) document.getElementById("who").replaceChildren(h("b", {}, usd(p.equity)), `${p.account === "alpaca" ? "Alpaca paper" : "Built-in account"}${p.auto ? ", automatic" : ""}`); }
function draw() {
  const id = page(), fresh = shown !== id, y = scrollY; if (!fresh && main.contains(document.activeElement) && document.activeElement.matches("input:not([type=checkbox]), select")) return who();
  if (id === "live") { if (!live.root.isConnected) { document.body.insertBefore(live.root, main); live.start(); } } else live.root.remove();
  main.replaceChildren(...[PAGES[id][1]()].flat(3).filter(Boolean)); who(); document.title = `${PAGES[id][0]} | OptEdge`;
  if (fresh && id === "rival") loadRival();
  if (fresh) { shown = id; for (const a of document.querySelectorAll(".top nav a")) a.getAttribute("href") === "#" + id ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"); scrollTo(0, 0); const a = document.querySelector(".top nav a[aria-current]"); a.parentNode.scrollLeft = a.offsetLeft - a.parentNode.offsetLeft - 40; } else scrollTo(0, y);
}
addEventListener("hashchange", draw); draw();
fetch("/static/research.json").then(r => r.json()).then(d => { S.research = d; draw(); });
api("settings").then(c => { S.settings = c; S.level = c.level; draw(); }).catch(() => {});
