"""The extra data of the second research round (s90 and later). Run research/get_data.py first.

    python research/get_round2.py

Safe to run again: finished files are kept. The dashboard does not need any of this.

  etf_ohlc.parquet            open, high, low, close of SPY, QQQ and IWM           Yahoo Finance
  wing_quotes.parquet         far-from-the-money quotes 2011-2022, for s108, s111  cut out of the option chains of get_data.py
  xasset.parquet              other markets, for s105 only                         Yahoo Finance and FRED
  spy_2026_daily/             real SPY quotes of 2026, for s120 only               DoltHub, post-no-preference/options (about an hour)
  option_bars_check.parquet   traded prices of single options, for s103 only       Yahoo Finance. Only contracts that are listed on the day you run this,
                                                                                   so it cannot give the contracts of December 2026 again
"""
import io, logging, os, pathlib, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
import duckdb, numpy as np, pandas as pd, requests, yfinance as yf
from numba import njit, prange

ROOT = pathlib.Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT)); warnings.filterwarnings("ignore"); logging.getLogger("yfinance").setLevel(logging.CRITICAL)
from optedge import config
from optedge.pricing.black_scholes import implied_vol_one

T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True); day = lambda i: pd.DatetimeIndex(i).tz_localize(None).normalize(); EPOCH = np.datetime64("1970-01-01"); number = lambda d: int((np.datetime64(d) - EPOCH).astype(int))
OTHERS = "^TNX ^IRX ^TYX DX-Y.NYB GC=F CL=F HG=F ^RUT ^DJI ^GDAXI ^N225 ^HSI ^FTSE XLF XLK XLU XLP XLY XLV XLE XLI XLB HYG LQD IEF TLT EEM SMH ^VVIX ^SOX ^NYA JPY=X ES=F ^VIX9D ^GVZ ^OVX ^VXD ^VXEEM GLD USO SLV EFA FXI ^BKX ^XAU".split()
FRED = "DGS10 DGS2 DGS3MO BAA10Y AAA10Y DBAA DAAA T10Y3M T10YIE BAMLH0A0HYM2 DFF ICSA USEPUINDXD".split()
DOLT = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"; FIELDS = ["date", "expiration", "strike", "call_put", "bid", "ask", "vol", "delta"]


def etf_ohlc(out):
    def one(s): d = yf.Ticker(s).history(start="1993-01-01", auto_adjust=False)[["Open", "High", "Low", "Close"]]; return d.set_axis(day(d.index)).set_axis(["open", "high", "low", "close"], axis=1).assign(sym=s)
    pd.concat([one(s) for s in config.ETFS]).rename_axis("date").reset_index().to_parquet(out)


def xasset(out):
    def yahoo(s): c = yf.Ticker(s).history(start="1985-01-01", auto_adjust=True).Close; c = c.set_axis(day(c.index)); return s, c[~c.index.duplicated(keep="last")]
    def fred(s): d = pd.read_csv(io.StringIO(requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": s}, timeout=60).text)).set_axis(["d", "v"], axis=1); return "F_" + s, pd.to_numeric(d.v, errors="coerce").set_axis(pd.to_datetime(d.d))
    with ThreadPoolExecutor(8) as ex: L = list(ex.map(yahoo, OTHERS)) + list(ex.map(fred, FRED))
    pd.DataFrame(dict(L)).rename_axis("date").to_parquet(out)


@njit(parallel=True)
def ivs(m, S, k, T, r, cp):
    o = np.empty(len(m))
    for i in prange(len(m)): o[i] = implied_vol_one(m[i], S[i], k[i], T[i], r[i], 0., cp[i])
    return o


def wing_quotes(out):
    """Out-of-the-money quotes of every third day, with their volatility relative to the money and their distance from it in standard deviations."""
    parts = []
    for s in ("SPY", "QQQ"):
        con = duckdb.connect(); f = config.DATA / f"chain_{s}.parquet"; days = con.execute(f"select distinct d from '{f}' where d <= {number(config.VALID_END)} order by d").fetchnumpy()["d"]; Z = np.load(config.DATA / f"smile_{s}.npy"); z = pd.concat([pd.DataFrame(Z[:, j, :5], columns=["T", "F", "atm", "b", "c"]).assign(d=days) for j in range(5)]).dropna(); z = z[(z.d >= number("2011-01-01")) & (z.d % 3 == 0)]; z["e"] = (z.d + np.rint(z["T"] * 365)).astype(int); con.register("z", z)
        q = con.execute(f"select c.d, c.e, c.k, c.cp, c.bid, c.ask, z.T, z.F, z.atm, z.b, z.c from '{f}' c join z on c.d = z.d and c.e = z.e where c.bid > 0 and c.ask < 3 * c.bid + .05 and ((c.cp = 1 and c.k >= z.F) or (c.cp = -1 and c.k < z.F))").df(); g = lambda c: q[c].to_numpy(float); q["iv"] = ivs(.5 * (g("bid") + g("ask")), g("F"), g("k"), g("T"), np.zeros(len(q)), q.cp.to_numpy(np.int64)); q["x"] = np.log(q.k / q["F"]) / (q.atm * np.sqrt(q["T"])); q["sym"] = s; parts.append(q[np.isfinite(q.iv)])
    q = pd.concat(parts); q["ratio"] = q.iv / q.atm; q["quad"] = (1 + q.b * q.x + q.c * q.x ** 2).clip(.5, 3); q.to_parquet(out)


def spy_2026(folder):
    """One file per day. Interrupted? Run it again: it goes on where it stopped."""
    folder.mkdir(exist_ok=True); D = pd.read_parquet(config.DATA / "etf_ohlc.parquet").query("sym == 'SPY'").date; D = D[D.between("2025-12-22", "2026-12-21")]
    def one(d):
        f = folder / f"{d:%Y%m%d}.parquet"
        for _ in range(0 if f.exists() else 3):
            try:
                j = requests.get(DOLT, params={"q": f"select {', '.join(FIELDS)} from option_chain where act_symbol='SPY' and date='{d:%Y-%m-%d}'"}, timeout=90).json()
                if "rows" in j: pd.DataFrame(j["rows"], columns=FIELDS).to_parquet(f); return
            except (requests.RequestException, ValueError): pass
            time.sleep(3)
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, D))
    say("SPY quotes of 2026:", len(list(folder.glob("*.parquet"))), "of", len(D), "days")


def option_bars(out):
    todo = []
    for s in ("SPY", "QQQ"):
        t = yf.Ticker(s); px = float(t.history(period="10d").Close.dropna().iloc[-1])
        for e in t.options:
            if not 3 <= (pd.Timestamp(e) - pd.Timestamp.now().normalize()).days <= 60: continue
            c = t.option_chain(e)
            for cp, d in ((1, c.calls), (-1, c.puts)): d = d[(d.volume.fillna(0) > 300) & (d.strike / px).between(.88, 1.08)].nlargest(14, "volume"); todo += [(s, e, k, cp, name) for k, name in zip(d.strike, d.contractSymbol)]
    def one(a):
        s, e, k, cp, name = a; r = []
        for iv, per in (("1d", "3mo"), ("1h", "1mo")):
            h = yf.Ticker(name).history(period=per, interval=iv)
            if len(h): h.index = pd.DatetimeIndex(h.index).tz_convert("America/New_York").tz_localize(None); r.append(h[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower).assign(sym=s, exp=pd.Timestamp(e), k=k, cp=cp, iv=iv).rename_axis("ts").reset_index())
        return r
    with ThreadPoolExecutor(6) as ex: R = [x for r in ex.map(one, todo) for x in r]
    if not R: say("no option trades found: the exchange has not published today's volume yet. Try again on a trading day."); return
    pd.concat(R).to_parquet(out)


if __name__ == "__main__":
    for name, make in (("etf_ohlc.parquet", etf_ohlc), ("wing_quotes.parquet", wing_quotes), ("xasset.parquet", xasset), ("option_bars_check.parquet", option_bars)):
        f = config.DATA / name
        if f.exists(): say(name, "already here"); continue
        make(f); say(name, "done")
    spy_2026(config.DATA / "spy_2026_daily"); say("ready")
