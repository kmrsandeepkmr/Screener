#!/usr/bin/env python3
"""
Live NSE screener - F&O + Nifty 500
Run:  pip install yfinance pandas requests
      python screener.py
Upstox live data (optional; a 1-year read-only Analytics Token works: set UPSTOX_ACCESS_TOKEN to it, no daily login): set UPSTOX_API_KEY / UPSTOX_API_SECRET / UPSTOX_REDIRECT_URI,
      run `python screener.py login` once each day, then start normally. Without a token it uses Yahoo.
Open: http://localhost:8000  (phone: http://<computer-ip>:8000 on same Wi-Fi)

Bullish: price at/near day high AND price > fast and slow EMA (5 and 9)  (sorted by day chg % high->low)
Bearish: price at/near day low  AND price < fast and slow EMA (5 and 9)  (sorted by day chg % low->high)
"""
import io, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import pandas as pd, requests, yfinance as yf

PORT = int(os.environ.get("PORT", 8000))  # hosting services set PORT
REFRESH_SECS = 30  # seconds between scans during market hours
EMA_FAST, EMA_SLOW = 5, 9  # EMA periods
MIN_MOVE = 1.0     # bullish needs >= +1% since open, bearish <= -1%
MIN_PRICE = 30     # ignore stocks priced below this (Rs)
MAX_GAP = 5.0      # ignore stocks that gapped more than this % at the open
SKIP_MINUTES = 15  # no scanning in the first N minutes after the 9:15 open
SCORE_MOVE_CAP = 5.0  # % since open that earns the full move points (40)
SCORE_GAP_CAP = 1.0   # % beyond the slow EMA that earns the full EMA points (30)
CANDIDATES = 10  # strongest candidates per side, per universe (keeps Upstox API usage within limits)
CLOSED_CANDLES = False  # default for the page switch: True = EMA test uses only fully closed candles (Upstox mode), False = live price
UA = {"User-Agent": "Mozilla/5.0"}
N500_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
FNO_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
INDICES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SYMBOL", "UNDERLYING"}

def get_csv(url, local):
    """Download from NSE; fall back to a local file next to this script."""
    try:
        r = requests.get(url, headers=UA, timeout=20)
        r.raise_for_status()
        return pd.read_csv(io.StringIO(r.text))
    except Exception as e:
        if os.path.exists(local):
            return pd.read_csv(local)
        raise RuntimeError(f"Could not load {url} ({e}). Save the CSV as {local} and retry.")

def universe():
    n5 = get_csv(N500_URL, "nifty500.csv")
    n5.columns = [c.strip() for c in n5.columns]
    n500 = set(n5["Symbol"].astype(str).str.strip())
    try:
        fo = get_csv(FNO_URL, "fno.csv")
        fo.columns = [c.strip() for c in fo.columns]
        col = "SYMBOL" if "SYMBOL" in fo.columns else fo.columns[1]
        fno = {x.strip() for x in fo[col].astype(str)} - INDICES
    except Exception:  # e.g. NSE blocks the download: derive F&O stocks from Upstox futures
        fno = {i["underlying_symbol"] for i in nse_instruments()
               if i.get("segment") == "NSE_FO" and i.get("instrument_type") == "FUT"} - INDICES
    return sorted(n500 | fno), fno, n500

STATE = {"res": {"busy": True, "bull": [], "bear": [], "n": 0, "err": ""}}
CFG = {"tf": "1m", "tol": 0.3, "rank": "open", "closed": CLOSED_CANDLES}
WAKE = threading.Event()
LOCK = threading.Lock()

def score(move, off, gap, tol):
    """0-100 strength: 40 move since open + 30 closeness to day high/low + 30 distance beyond slow EMA.
    move/gap are in the trade direction (positive = good); off = % away from day high (bull) or low (bear)."""
    a = min(max(move, 0) / SCORE_MOVE_CAP, 1) * 40
    b = (1 - min(off / tol, 1)) * 30 if tol > 0 else 30
    c = min(max(gap, 0) / SCORE_GAP_CAP, 1) * 30
    return round(a + b + c)

def bull_ok(ltp, dh, op, tol):
    return dh <= tol and (ltp / op - 1) * 100 >= MIN_MOVE

def bear_ok(ltp, dl, op, tol):
    return dl <= tol and (ltp / op - 1) * 100 <= -MIN_MOVE

def scan(tf, tol, rank="open", closed=True):
    if tf == "3m":  # Yahoo has no 3-minute candles
        tf = "5m"
    syms, fno, n500 = universe()
    daily = tf == "1d"
    df = yf.download([s + ".NS" for s in syms], period="6mo" if daily else "5d", interval=tf,
                     group_by="ticker", threads=True, progress=False, auto_adjust=False)
    bull, bear, n = [], [], 0
    for s in syms:
        try:
            d = df[s + ".NS"].dropna(subset=["Close"])
            if len(d) < 22:
                continue
            c = d["Close"]
            ef = float(c.ewm(span=EMA_FAST, adjust=False).mean().iloc[-1])
            es = float(c.ewm(span=EMA_SLOW, adjust=False).mean().iloc[-1])
            ltp = float(c.iloc[-1])
            if daily:
                hi, lo, prev = float(d["High"].iloc[-1]), float(d["Low"].iloc[-1]), float(c.iloc[-2])
                op = float(d["Open"].iloc[-1])
            else:
                days = d.index.date
                m = days == days[-1]
                if m.all():
                    continue
                t = d[m]
                hi, lo, prev = float(t["High"].max()), float(t["Low"].min()), float(c[~m].iloc[-1])
                op = float(t["Open"].iloc[0])
            if ltp < MIN_PRICE or abs(op / prev - 1) * 100 > MAX_GAP:
                continue
            n += 1
            row = dict(s=s, fno=s in fno, n5=s in n500, ltp=round(ltp, 2), chg=round((ltp / prev - 1) * 100, 2), cho=round((ltp / op - 1) * 100, 2),
                       dh=round((hi - ltp) / hi * 100, 2), dl=round((ltp - lo) / lo * 100, 2),
                       ef=round(ef, 2), es=round(es, 2), hi=round(hi, 2), lo=round(lo, 2))
            if bull_ok(ltp, row["dh"], op, tol) and ltp > ef and ltp > es:
                row["score"] = score(row["cho"], row["dh"], (ltp / es - 1) * 100, tol)
                bull.append(row)
            if bear_ok(ltp, row["dl"], op, tol) and ltp < ef and ltp < es:
                row["score"] = score(-row["cho"], row["dl"], (1 - ltp / es) * 100, tol)
                bear.append(row)
        except Exception:
            continue
    bull.sort(key=lambda r: -r["cho" if rank == "open" else "chg"])
    bear.sort(key=lambda r: r["cho" if rank == "open" else "chg"])
    return bull, bear, n


# ---------------- Upstox data source ----------------
UPX = "https://api.upstox.com"
TOKEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "upstox_token.txt")

def get_token():
    t = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if not t and os.path.exists(TOKEN_FILE):
        t = open(TOKEN_FILE).read().strip()
    return t

def login():
    """One-time-per-day login: python screener.py login  (needs UPSTOX_API_KEY, UPSTOX_API_SECRET, UPSTOX_REDIRECT_URI)"""
    key, sec, uri = (os.environ.get(k, "") for k in ("UPSTOX_API_KEY", "UPSTOX_API_SECRET", "UPSTOX_REDIRECT_URI"))
    if not (key and sec and uri):
        sys.exit("Set UPSTOX_API_KEY, UPSTOX_API_SECRET and UPSTOX_REDIRECT_URI first.")
    print("Open this link, log in, then copy the code=... value from the address you land on:")
    print(f"{UPX}/v2/login/authorization/dialog?client_id={key}&redirect_uri={quote(uri, safe='')}&response_type=code")
    code = input("Paste code: ").strip()
    r = requests.post(f"{UPX}/v2/login/authorization/token", headers={"Accept": "application/json"},
                      data=dict(code=code, client_id=key, client_secret=sec, redirect_uri=uri,
                                grant_type="authorization_code"), timeout=30)
    r.raise_for_status()
    open(TOKEN_FILE, "w").write(r.json()["access_token"])
    print("Token saved. Now run: python screener.py")

_INST = []
def nse_instruments():
    if not _INST:
        import gzip
        r = requests.get("https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz", timeout=90)
        r.raise_for_status()
        _INST.extend(json.loads(gzip.decompress(r.content)))
    return _INST

_KEYS = {}
def instrument_keys():
    """NSE trading symbol -> Upstox instrument_key (cached)."""
    if not _KEYS:
        for i in nse_instruments():
            if i.get("segment") == "NSE_EQ" and i.get("instrument_type") == "EQ":
                _KEYS[i["trading_symbol"]] = i["instrument_key"]
    return _KEYS

def get(url, H, **kw):
    r = requests.get(url, headers=H, timeout=30, **kw)
    if r.status_code == 429:
        time.sleep(1.5)
        r = requests.get(url, headers=H, timeout=30, **kw)
    if r.status_code == 401:
        raise RuntimeError("Upstox token expired or invalid - run: python screener.py login")
    r.raise_for_status()
    return r.json()

def scan_upstox(tf, tol, rank="open", closed=True):
    H = {"Authorization": "Bearer " + get_token(), "Accept": "application/json"}
    syms, fno, n500 = universe()
    keys = instrument_keys()
    rev = {v: k for k, v in keys.items()}
    syms = [s for s in syms if s in keys]
    # 1) One batched call per 100 stocks: LTP, day high/low, previous close
    quotes, prevs = {}, {}
    def sym_of(k, v):
        return rev.get(v.get("instrument_token")) or k.split(":")[-1]
    # Quotes in batches of 200: day high/low from OHLC, previous close ("cp") from LTP
    for i in range(0, len(syms), 200):
        ks = ",".join(keys[x] for x in syms[i:i + 200])
        d = get(UPX + "/v3/market-quote/ohlc", H, params={"instrument_key": ks, "interval": "1d"})
        for k, v in (d.get("data") or {}).items():
            quotes[sym_of(k, v)] = v
        d = get(UPX + "/v3/market-quote/ltp", H, params={"instrument_key": ks})
        for k, v in (d.get("data") or {}).items():
            prevs[sym_of(k, v)] = v
    cands = []
    for s, v in quotes.items():
        lv, pv = v.get("live_ohlc") or {}, prevs.get(s) or {}
        hi, lo = lv.get("high"), lv.get("low")
        ltp = v.get("last_price") or pv.get("last_price") or lv.get("close")
        prev = pv.get("cp") or (v.get("prev_ohlc") or {}).get("close")
        if not (ltp and hi and lo and prev):
            continue
        op = lv.get("open") or prev
        if ltp < MIN_PRICE or abs(op / prev - 1) * 100 > MAX_GAP:
            continue
        dh, dl = (hi - ltp) / hi * 100, (ltp - lo) / lo * 100
        if bull_ok(ltp, dh, op, tol) or bear_ok(ltp, dl, op, tol):
            cands.append((s, ltp, hi, lo, prev, dh, dl, op))
    n = len(quotes)
    if n and not any((v.get("live_ohlc") or {}).get("high") for v in quotes.values()):
        raise RuntimeError("Unexpected Upstox OHLC response: " + str(next(iter(quotes.values())))[:300])
    if n and not any(p.get("cp") for p in prevs.values()) and not any(v.get("prev_ohlc") for v in quotes.values()):
        raise RuntimeError("Upstox gave no previous close: " + str(next(iter(prevs.values()), {}))[:300])
    # Keep API usage low: candles only for the strongest candidates per side, per universe
    keep = set()
    for side, desc in (("bull", True), ("bear", False)):
        ok = (lambda c: bull_ok(c[1], c[5], c[7], tol)) if side == "bull" else (lambda c: bear_ok(c[1], c[6], c[7], tol))
        pool = sorted((c for c in cands if ok(c)), key=lambda c: c[1] / (c[7] if rank == "open" else c[4]), reverse=desc)
        for flag in (fno, n500):
            keep.update(c[0] for c in [c for c in pool if c[0] in flag][:CANDIDATES])
    cands = [c for c in cands if c[0] in keep]
    # 2) Candles for EMA only for stocks already near their day high/low
    iv = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "1h": 60}[tf]
    def ema(c):
        try:
            d = get(f"{UPX}/v3/historical-candle/intraday/{quote(keys[c[0]], safe='')}/minutes/{iv}", H)
            cs = d["data"]["candles"][::-1]
            if closed:  # drop the candle that is still forming
                cut = ist_now() - timedelta(minutes=iv)
                cs = [x for x in cs if pd.Timestamp(x[0]) <= cut]
            cl = pd.Series([x[4] for x in cs])
            if len(cl) < 3:
                return None
            return (cl.ewm(span=EMA_FAST, adjust=False).mean().iloc[-1],
                    cl.ewm(span=EMA_SLOW, adjust=False).mean().iloc[-1], cl.iloc[-1])
        except RuntimeError:
            raise
        except Exception:
            return None
    with ThreadPoolExecutor(8) as ex:
        emas = list(ex.map(ema, cands))
    bull, bear = [], []
    for (s, ltp, hi, lo, prev, dh, dl, op), e in zip(cands, emas):
        if not e:
            continue
        ef, es = float(e[0]), float(e[1])
        px = float(e[2]) if closed else ltp  # price compared with the EMAs
        row = dict(s=s, fno=s in fno, n5=s in n500, ltp=round(ltp, 2), chg=round((ltp / prev - 1) * 100, 2), cho=round((ltp / op - 1) * 100, 2),
                   dh=round(dh, 2), dl=round(dl, 2), ef=round(ef, 2), es=round(es, 2), hi=hi, lo=lo)
        if bull_ok(ltp, dh, op, tol) and px > ef and px > es:
            row["score"] = score(row["cho"], dh, (px / es - 1) * 100, tol)
            bull.append(row)
        if bear_ok(ltp, dl, op, tol) and px < ef and px < es:
            row["score"] = score(-row["cho"], dl, (1 - px / es) * 100, tol)
            bear.append(row)
    bull.sort(key=lambda r: -r["cho" if rank == "open" else "chg"])
    bear.sort(key=lambda r: r["cho" if rank == "open" else "chg"])
    return bull, bear, n

def use_upstox(tf):
    return bool(get_token()) and tf != "1d"

def scan_any(tf, tol, rank="open", closed=True):
    return scan_upstox(tf, tol, rank, closed) if use_upstox(tf) else scan(tf, tol, rank, closed)

def lan_ip():
    import socket
    try:
        x = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        x.connect(("8.8.8.8", 80))
        ip = x.getsockname()[0]
        x.close()
        return ip
    except Exception:
        return "your-computer-ip"

def ist_now():
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=5, minutes=30)))

def market_open():
    t = ist_now()
    return t.weekday() < 5 and (9, 15) <= (t.hour, t.minute) <= (15, 35)

SEEN = {"date": "", "cfg": None, "bull": {}, "bear": {}}
SEEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen_today.json")

def update_seen(bull, bear, cfg):
    """Remember every stock that qualified today, with the time it first appeared."""
    t = ist_now()
    key = [cfg["tf"], cfg["tol"], cfg["closed"]]
    if SEEN["date"] != t.date().isoformat() or SEEN["cfg"] != key:  # new day or new candle/tolerance: start fresh
        SEEN.update(date=t.date().isoformat(), cfg=key, bull={}, bear={})
    now = t.strftime("%H:%M:%S")
    for side, rows in (("bull", bull), ("bear", bear)):
        for r in rows:
            e = SEEN[side].get(r["s"])
            if e is None:
                SEEN[side][r["s"]] = dict(s=r["s"], fno=r["fno"], n5=r["n5"], t0=now, p0=r["ltp"], t1=now, p1=r["ltp"])
            else:
                e["t1"], e["p1"] = now, r["ltp"]
    try:
        json.dump(SEEN, open(SEEN_FILE, "w"))
    except Exception:
        pass

def seen_view():
    live = {k: {r["s"] for r in STATE["res"].get(k, [])} for k in ("bull", "bear")}
    return {k: sorted(({**e, "live": e["s"] in live[k]} for e in SEEN[k].values()), key=lambda e: e["t0"])
            for k in ("bull", "bear")}

def in_skip_window():
    t = ist_now()
    m = t.hour * 60 + t.minute - (9 * 60 + 15)
    return t.weekday() < 5 and 0 <= m < SKIP_MINUTES

def worker():
    while True:
        with LOCK:
            cfg = dict(CFG)
        if in_skip_window():
            STATE["res"] = dict(busy=False, bull=[], bear=[], n=0, err="", cfg=cfg,
                                ts=ist_now().strftime("%H:%M:%S") + " IST", src="Upstox", fast=EMA_FAST, slow=EMA_SLOW,
                                note=f"First {SKIP_MINUTES} minutes skipped - scanning starts at 9:30 IST")
            WAKE.wait(30)
            WAKE.clear()
            continue
        STATE["res"]["busy"] = True
        try:
            bull, bear, n = scan_any(**cfg)
            STATE["res"] = dict(busy=False, bull=bull, bear=bear, n=n, err="", cfg=cfg,
                                ts=ist_now().strftime("%H:%M:%S") + " IST",
                                src="Upstox" if use_upstox(cfg["tf"]) else "Yahoo (delayed)",
                                fast=EMA_FAST, slow=EMA_SLOW)
            if market_open():
                update_seen(bull, bear, cfg)
        except Exception as e:
            STATE["res"] = dict(busy=False, bull=[], bear=[], n=0, err=str(e), cfg=cfg)
        WAKE.wait(REFRESH_SECS if market_open() else 600)
        WAKE.clear()

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NSE Screener</title>
<style>
:root{--bg:#fff;--fg:#1a1a1a;--mut:#6b7280;--card:#f6f7f9;--g:#0a8f4e;--r:#c62828;--b:#e3e5e8}
@media(prefers-color-scheme:dark){:root{--bg:#121417;--fg:#e8e9eb;--mut:#9aa0a8;--card:#1b1e23;--g:#3ddc84;--r:#ff6b6b;--b:#2a2e35}}
*{box-sizing:border-box}body{margin:0;padding:14px;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;max-width:720px;margin:auto}
h1{font-size:18px;margin:0 0 10px}h2{font-size:15px;margin:16px 0 8px}
.seg{display:flex;border:1px solid var(--b);border-radius:8px;overflow:hidden;margin-bottom:10px}
.seg button{flex:1;padding:10px;border:0;background:var(--card);color:var(--fg);font:inherit;font-weight:600}
.seg button.on{background:var(--fg);color:var(--bg)}
.bar{display:flex;gap:8px;align-items:flex-end}
.bar div{flex:1}label{display:block;color:var(--mut);font-size:11px;margin-bottom:3px}
select,input,.go{width:100%;background:var(--card);color:var(--fg);border:1px solid var(--b);border-radius:6px;padding:8px;font:inherit}
.go{font-weight:600}
.st{color:var(--mut);font-size:12px;margin-top:8px}
.w{border:1px solid var(--b);border-radius:8px;overflow:hidden}
table{width:100%;border-collapse:collapse}
th,td{padding:9px 8px;text-align:right;border-bottom:1px solid var(--b)}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:500;font-size:11px}
tr:last-child td{border-bottom:0}.g{color:var(--g)}.r{color:var(--r)}
small{display:block;color:var(--mut);font-size:11px;margin-top:2px}
</style></head><body>
<h1>NSE Live Screener</h1>
<div class="seg"><button id="t_fno" class="on">F&amp;O</button><button id="t_n5">Nifty 500</button><button id="t_top">Top 10</button><button id="t_seen">Seen</button></div>
<div class="bar">
<div><label>Candle</label><select id="tf"><option selected>1m</option><option>3m</option><option>5m</option><option>15m</option><option>1h</option><option value="1d">1d</option></select></div>
<div><label>Near high/low %</label><input id="tol" type="number" step="0.1" value="0.3"></div>
<div><label>&nbsp;</label><button class="go" id="now">Refresh now</button></div>
</div>
<div class="bar" style="margin-top:8px"><div><label>Rank &amp; shortlist by</label><select id="rank"><option value="open" selected>Move since today's open</option><option value="close">Move vs previous close</option></select></div><div><label>Trend test uses</label><select id="cd"><option value="1">Closed candle</option><option value="0" selected>Live price</option></select></div></div>
<div class="st" id="st">Loading...</div>
<h2 class="g" id="hb">Top 5 Bullish</h2><div class="w"><table id="bull"></table></div>
<h2 class="r" id="hr">Top 5 Bearish</h2><div class="w"><table id="bear"></table></div>
<script>
const $=id=>document.getElementById(id);
let tab="fno",D=null,timer=null;
function tbl(el,rows,bull){
  let h="<tr><th>Stock</th><th>Chg %</th><th>Open %</th><th>"+(bull?"Off high %":"Off low %")+"</th></tr>";
  if(!rows.length)h+='<tr><td colspan="4" style="text-align:center;color:var(--mut)">No stocks match right now</td></tr>';
  const cl=v=>v>=0?"g":"r",sg=v=>(v>0?"+":"")+v;
  rows.forEach(r=>{h+=`<tr><td>${r.s}<small>Score ${r.score} | LTP ${r.ltp} | EMA ${D.fast}/${D.slow}: ${r.ef} / ${r.es}</small></td><td class="${cl(r.chg)}">${sg(r.chg)}</td><td class="${cl(r.cho)}">${sg(r.cho)}</td><td>${bull?r.dh:r.dl}</td></tr>`});
  el.innerHTML=h;
}
function seenTbl(el,rows){
  let h="<tr><th>Stock</th><th>First seen</th><th>Price then</th><th>Now</th></tr>";
  if(!rows.length)h+='<tr><td colspan="4" style="text-align:center;color:var(--mut)">Nothing has qualified yet today</td></tr>';
  rows.forEach(r=>{h+=`<tr><td>${r.s}<small>${r.fno?"F&amp;O | ":""}last seen ${r.t1}</small></td><td>${r.t0}</td><td>${r.p0}</td><td>${r.live?'<span class="g">Live '+r.p1+'</span>':'Dropped ('+r.p1+')'}</td></tr>`});
  el.innerHTML=h;
}
function render(){
  if(!D)return;
  const T=tab==="seen"?["Seen today - bullish","Seen today - bearish"]:tab==="top"?["Top 10 bullish by strength","Top 10 bearish by strength"]:["Top 5 Bullish","Top 5 Bearish"];
  $("hb").textContent=T[0];$("hr").textContent=T[1];
  if(tab==="seen"){const z=D.seen||{bull:[],bear:[]};seenTbl($("bull"),z.bull);seenTbl($("bear"),z.bear);return}
  if(tab==="top"){const by=(x,y)=>y.score-x.score;tbl($("bull"),D.bull.slice().sort(by).slice(0,10),true);tbl($("bear"),D.bear.slice().sort(by).slice(0,10),false);return}
  const k=tab==="fno"?"fno":"n5";
  tbl($("bull"),D.bull.filter(x=>x[k]).slice(0,5),true);
  tbl($("bear"),D.bear.filter(x=>x[k]).slice(0,5),false);
}
async function load(now){
  clearTimeout(timer);
  const tf=$("tf").value,tol=parseFloat($("tol").value)||0.3,rank=$("rank").value,cd=$("cd").value;
  let busy=true;
  try{
    D=await (await fetch(`/api/scan?tf=${tf}&tol=${tol}&rank=${rank}&closed=${cd}${now?"&now=1":""}`)).json();
    const stale=!D.cfg||D.cfg.tf!==tf||D.cfg.tol!==tol||D.cfg.rank!==rank||(D.cfg.closed?"1":"0")!==cd;
    busy=D.busy||stale;
    if(!stale)render();
    $("st").textContent=D.err?("Error: "+D.err):D.note?D.note:busy?"Scanning, this can take a minute...":`Updated ${D.ts} | ${D.n} stocks scanned | ${D.src} | auto-refresh every 30 sec`;
  }catch(e){$("st").textContent="Server not reachable"}
  timer=setTimeout(()=>load(false),busy?5000:15000);
}
["fno","n5","top","seen"].forEach(k=>{$("t_"+k).onclick=()=>{tab=k;["fno","n5","top","seen"].forEach(j=>{$("t_"+j).className=j===k?"on":""});render()}});
$("tf").onchange=()=>load(false);$("tol").onchange=()=>load(false);$("rank").onchange=()=>load(false);$("cd").onchange=()=>load(false);$("now").onclick=()=>load(true);
load(false);
</script></body></html>
"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/scan":
            q = parse_qs(u.query)
            tf = q.get("tf", ["1m"])[0]
            try:
                tol = float(q.get("tol", ["0.3"])[0])
            except ValueError:
                tol = 0.3
            if tf not in ("1m", "3m", "5m", "15m", "1h", "1d"):
                tf = "1m"
            rank = q.get("rank", ["open"])[0]
            if rank not in ("close", "open"):
                rank = "open"
            closed = q.get("closed", ["1" if CLOSED_CANDLES else "0"])[0] != "0"
            with LOCK:
                changed = CFG["tf"] != tf or CFG["tol"] != tol or CFG["rank"] != rank or CFG["closed"] != closed
                CFG.update(tf=tf, tol=tol, rank=rank, closed=closed)
            if changed or q.get("now"):
                WAKE.set()
            body, ct = json.dumps({**STATE["res"], "seen": seen_view()}).encode(), "application/json"
        else:
            body, ct = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "login":
        login()
        sys.exit()
    try:
        SEEN.update(json.load(open(SEEN_FILE)))
    except Exception:
        pass
    threading.Thread(target=worker, daemon=True).start()
    print(f"On this computer: http://localhost:{PORT}")
    print(f"On your phone (same Wi-Fi): http://{lan_ip()}:{PORT}")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
