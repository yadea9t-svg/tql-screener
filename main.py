import json
import os
import pickle
import re
import time
from datetime import datetime
import pandas as pd
import pytz
import requests
import yfinance as yf
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI()

STOCK_LIST_FILE = "idx_tickers.json"
CACHE_FILE = "market_data_cache.pkl"
DATA_CACHE = {}

def get_all_idx_tickers() -> list[str]:
    if os.path.exists(STOCK_LIST_FILE):
        if (time.time() - os.path.getmtime(STOCK_LIST_FILE)) / 86400 < 7:
            with open(STOCK_LIST_FILE, "r") as f:
                return json.load(f)

    tickers = []
    try:
        url = "https://githubusercontent.com"
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            tickers = [f"{item['kode']}.JK" for item in resp.json() if len(item.get("kode", "")) == 4]
    except Exception:
        pass

    if not tickers:
        tickers = ["BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "TLKM.JK", "ASII.JK", "GOTO.JK", "ADRO.JK", "UNTR.JK", "PGAS.JK"]

    with open(STOCK_LIST_FILE, "w") as f:
        json.dump(tickers, f)
    return tickers

def load_market_data(force_refresh: bool = False):
    global DATA_CACHE
    today_str = datetime.now().strftime("%Y-%m-%d")

    if not force_refresh and os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "rb") as f:
            saved = pickle.load(f)
            if saved.get("date") == today_str and len(saved.get("data", {})) > 0:
                DATA_CACHE = saved["data"]
                return

    tickers = get_all_idx_tickers()
    new_cache = {}
    for i in range(0, len(tickers), 150):
        batch = tickers[i : i + 150]
        try:
            raw = yf.download(batch, period="6mo", interval="1d", group_by="ticker", threads=True, progress=False)
            for t in batch:
                try:
                    df = raw[t].dropna()
                    if len(df) >= 20:
                        df = df.copy()
                        df["value"] = df["Close"] * df["Volume"]
                        new_cache[t.replace(".JK", "")] = df
                except KeyError:
                    continue
        except Exception:
            pass
        time.sleep(1)

    DATA_CACHE = new_cache
    with open(CACHE_FILE, "wb") as f:
        pickle.dump({"date": today_str, "data": DATA_CACHE}, f)

def transpile_tql(formula: str) -> str:
    f = formula.strip()
    f = re.sub(r'\b(\d+(?:\.\d+)?)K\b', r'(\1*1e3)', f)
    f = re.sub(r'\b(\d+(?:\.\d+)?)M\b', r'(\1*1e6)', f)
    f = re.sub(r'\b(\d+(?:\.\d+)?)B\b', r'(\1*1e9)', f)
    f = re.sub(r'\b(\d+(?:\.\d+)?)T\b', r'(\1*1e12)', f)

    f = re.sub(r'\brsi\b(?!\s*\()', 'rsi(14)', f)
    f = re.sub(r'\bsma(\d+)\b', r'sma(\1)', f)
    f = re.sub(r'\bema(\d+)\b', r'ema(\1)', f)

    tok = r'[a-zA-Z_][a-zA-Z0-9_]*(?:\([^()]*\))?'
    f = re.sub(rf'\bprev_?(\d+)\s+({tok})', r'prev(\2, \1)', f)
    f = re.sub(rf'\bprev\s+({tok})', r'prev(\1, 1)', f)

    side = r'[a-zA-Z0-9_.*+/()-]+'
    f = re.sub(rf'({side})\s+(?:cross_up|xu)\s+({side})', r'cross_up(\1, \2)', f)
    f = re.sub(rf'({side})\s+(?:cross_down|xd)\s+({side})', r'cross_down(\1, \2)', f)

    parts = re.split(r'\b(and|or)\b', f)
    out = []
    for p in parts:
        p = p.strip()
        if p == 'and': out.append('&')
        elif p == 'or': out.append('|')
        elif p: out.append(f'({p})')
    return ' '.join(out)

def evaluate_tql(df: pd.DataFrame, formula: str) -> bool:
    c, o, h, l, v, val = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"], df["value"]
    def sma(p, s=c): return s.rolling(window=int(p)).mean()
    def ema(p, s=c): return s.ewm(span=int(p), adjust=False).mean()
    def rsi(p=14, s=c):
        d = s.diff()
        g = d.where(d > 0, 0).rolling(window=int(p)).mean()
        ls = (-d.where(d < 0, 0)).rolling(window=int(p)).mean()
        return 100 - (100 / (1 + (g / ls)))
    def prev(s, n=1): return s.shift(int(n))
    def cross_up(s1, s2):
        s2_s = pd.Series(s2, index=c.index) if isinstance(s2, (int, float)) else s2
        return (s1.shift(1) <= s2_s.shift(1)) & (s1 > s2_s)
    def cross_down(s1, s2):
        s2_s = pd.Series(s2, index=c.index) if isinstance(s2, (int, float)) else s2
        return (s1.shift(1) >= s2_s.shift(1)) & (s1 < s2_s)

    env = {"close": c, "open": o, "high": h, "low": l, "volume": v, "value": val,
           "sma": sma, "ema": ema, "rsi": rsi, "prev": prev, "cross_up": cross_up, "cross_down": cross_down}
    expr = transpile_tql(formula)
    try:
        return bool(eval(expr, {"__builtins__": None}, env).iloc[-1])
    except Exception as e:
        raise ValueError(f"Sintaks salah: {e}")

wib = pytz.timezone("Asia/Jakarta")
scheduler = BackgroundScheduler(timezone=wib)
scheduler.add_job(lambda: load_market_data(True), CronTrigger(day_of_week="mon-fri", hour=16, minute=30, timezone=wib))

@app.on_event("startup")
def on_start():
    load_market_data(False)
    scheduler.start()

class ScreenerReq(BaseModel):
    formula: str

@app.get("/ping")
def ping():
    return {"status": "alive", "cached_stocks": len(DATA_CACHE)}

@app.post("/api/run")
def api_run(req: ScreenerReq):
    t0 = time.time()
    res_list = []
    for code, df in DATA_CACHE.items():
        try:
            if evaluate_tql(df, req.formula):
                cls = float(df["Close"].iloc[-1])
                prv = float(df["Close"].iloc[-2])
                chg = (cls - prv) / prv * 100
                val_b = float(df["value"].iloc[-1]) / 1e9
                res_list.append({"code": code, "close": cls, "chg": round(chg, 2), "val": round(val_b, 1)})
        except ValueError as err:
            return {"status": "error", "msg": str(err)}
    res_list.sort(key=lambda x: x["val"], reverse=True)
    return {"status": "ok", "ms": int((time.time() - t0) * 1000), "data": res_list}

@app.post("/api/refresh")
def api_refresh():
    load_market_data(True)
    return {"status": "ok", "total": len(DATA_CACHE)}

import base64

UI_B64 = (
    "PCFET0NUWVBFIGh0bWw+PGh0bWwgbGFuZz0iaWQiPjxoZWFkPjxtZXRhIGNoYXJzZXQ9IlVURi04Ij48bWV0YSBuYW1lPSJ2aWV3cG9ydCIgY29udGVudD0id2lkdGg9ZGV2aWNlLXdpZHRoLCBpbml0aWFsLXNjYWxlPTEuMCwgbWF4aW11bS1zY2FsZT0xLjAsIHVzZXItc2NhbGFibGU9bm8iPjxtZXRhIG5hbWU9Im1vYmlsZS13ZWItYXBwLWNhcGFibGUiIGNvbnRlbnQ9InllcyI+PG1ldGEgbmFtZT0idGhlbWUtY29sb3IiIGNvbnRlbnQ9IiMwZjE3MmEiPjx0aXRsZT5UUUwgU2NyZWVuZXI8L3RpdGxlPjxzdHlsZT4qIHsgYm94LXNpemluZzogYm9yZGVyLWJveDsgZm9udC1mYW1pbHk6IC1hcHBsZS1zeXN0ZW0sIHNhbnMtc2VyaWY7IH0gYm9keSB7IG1hcmdpbjogMDsgYmFja2dyb3VuZDogIzBmMTcyYTsgY29sb3I6ICNmOGZhZmM7IHBhZGRpbmctYm90dG9tOiAzMHB4OyB9IC5oZWFkZXIgeyBiYWNrZ3JvdW5kOiAjMWUyOTNiOyBwYWRkaW5nOiAxNHB4IDE2cHg7IGRpc3BsYXk6IGZsZXg7IGp1c3RpZnktY29udGVudDogc3BhY2UtYmV0d2VlbjsgYWxpZ24taXRlbXM6IGNlbnRlcjsgcG9zaXRpb246IHN0aWNreTsgdG9wOiAwOyBib3JkZXItYm90dG9tOiAxcHggc29saWQgIzMzNDE1NTsgfSAuaGVhZGVyIGgxIHsgbWFyZ2luOiAwOyBmb250LXNpemU6IDE4cHg7IGNvbG9yOiAjMzhiZGY4OyB9IC5idG4tc20geyBiYWNrZ3JvdW5kOiAjMzM0MTU1OyBjb2xvcjogI2UyZThmMDsgYm9yZGVyOiBub25lOyBwYWRkaW5nOiA2cHggMTBweDsgYm9yZGVyLXJhZGl1czogNnB4OyBmb250LXNpemU6IDEycHg7IH0gLmNvbnRhaW5lciB7IHBhZGRpbmc6IDE0cHg7IG1heC13aWR0aDogNjAwcHg7IG1hcmdpbjogYXV0bzsgfSB0ZXh0YXJlYSB7IHdpZHRoOiAxMDAlOyBoZWlnaHQ6IDk1cHg7IGJhY2tncm91bmQ6ICMxZTI5M2I7IGNvbG9yOiAjMzhiZGY4OyBib3JkZXI6IDFweCBzb2xpZCAjNDc1NTY5OyBib3JkZXItcmFkaXVzOiAxMHB4OyBwYWRkaW5nOiAxMnB4OyBmb250LWZhbWlseTogbW9ub3NwYWNlOyBmb250LXNpemU6IDE1cHg7IG91dGxpbmU6IG5vbmU7IH0gLmNoaXBzIHsgZGlzcGxheTogZmxleDsgZ2FwOiA2cHg7IG92ZXJmbG93LXg6IGF1dG87IHBhZGRpbmc6IDEwcHggMDsgfSAuY2hpcCB7IGJhY2tncm91bmQ6ICMxZTI5M2I7IGNvbG9yOiAjY2JkNWUxOyBib3JkZXI6IDFweCBzb2xpZCAjMzM0MTU1OyBwYWRkaW5nOiA2cHggMTBweDsgYm9yZGVyLXJhZGl1czogNnB4OyBmb250LWZhbWlseTogbW9ub3NwYWNlOyBmb250LXNpemU6IDEzcHg7IHdoaXRlLXNwYWNlOiBub3dyYXA7IH0gLmJ0bi1yb3cgeyBkaXNwbGF5OiBmbGV4OyBnYXA6IDhweDsgfSAuYnRuLXJ1biB7IGZsZXg6IDE7IGJhY2tncm91bmQ6ICMwMjg0Yzc7IGNvbG9yOiB3aGl0ZTsgYm9yZGVyOiBub25lOyBwYWRkaW5nOiAxM3B4OyBib3JkZXItcmFkaXVzOiAxMHB4OyBmb250LXNpemU6IDE2cHg7IGZvbnQtd2VpZ2h0OiBib2xkOyB9IC5idG4tc2F2ZSB7IGJhY2tncm91bmQ6ICMxZTI5M2I7IGNvbG9yOiAjMzhiZGY4OyBib3JkZXI6IDFweCBzb2xpZCAjMzhiZGY4OyBwYWRkaW5nOiAwIDE0cHg7IGJvcmRlci1yYWRpdXM6IDEwcHg7IGZvbnQtc2l6ZTogMTRweDsgZm9udC13ZWlnaHQ6IGJvbGQ7IH0gLmZhdi1ib3ggeyBtYXJnaW4tdG9wOiAxMHB4OyBkaXNwbGF5OiBmbGV4OyBnYXA6IDZweDsgb3ZlcmZsb3cteDogYXV0bzsgfSAuZmF2LWNoaXAgeyBiYWNrZ3JvdW5kOiByZ2JhKDU2LDE4OSwyNDgsMC4xMik7IGNvbG9yOiAjMzhiZGY4OyBib3JkZXI6IDFweCBzb2xpZCByZ2JhKDU2LDE4OSwyNDgsMC4zKTsgcGFkZGluZzogNXB4IDEwcHg7IGJvcmRlci1yYWRpdXM6IDE2cHg7IGZvbnQtc2l6ZTogMTJweDsgd2hpdGUtc3BhY2U6IG5vd3JhcDsgfSAuZXJyb3IgeyBjb2xvcjogI2Y4NzE3MTsgZm9udC1zaXplOiAxM3B4OyBtYXJnaW4tdG9wOiA4cHg7IH0gLm1ldGEgeyBkaXNwbGF5OiBmbGV4OyBqdXN0aWZ5LWNvbnRlbnQ6IHNwYWNlLWJldHdlZW47IGZvbnQtc2l6ZTogMTNweDsgY29sb3I6ICM5NGEzYjg7IG1hcmdpbjogMTRweCAwIDhweDsgfSAuY2FyZCB7IGJhY2tncm91bmQ6ICMxZTI5M2I7IHBhZGRpbmc6IDEycHggMTRweDsgYm9yZGVyLXJhZGl1czogMTBweDsgbWFyZ2luLWJvdHRvbTogOHB4OyBkaXNwbGF5OiBmbGV4OyBqdXN0aWZ5LWNvbnRlbnQ6IHNwYWNlLWJldHdlZW47IGFsaWduLWl0ZW1zOiBjZW50ZXI7IGJvcmRlcjogMXB4IHNvbGlkICMzMzQxNTU7IH0gLmNvZGUgeyBmb250LXNpemU6IDE3cHg7IGZvbnQtd2VpZ2h0OiBib2xkOyB9IC52YWwgeyBmb250LXNpemU6IDEycHg7IGNvbG9yOiAjOTRhM2I4OyBtYXJnaW4tdG9wOiAycHg7IH0gLnByaWNlIHsgZm9udC1zaXplOiAxNnB4OyBmb250LXdlaWdodDogYm9sZDsgdGV4dC1hbGlnbjogcmlnaHQ7IH0gLmJhZGdlIHsgZm9udC1zaXplOiAxMnB4OyBmb250LXdlaWdodDogYm9sZDsgcGFkZGluZzogMnB4IDZweDsgYm9yZGVyLXJhZGl1czogNHB4OyBkaXNwbGF5OiBpbmxpbmUtYmxvY2s7IG1hcmdpbi10b3A6IDNweDsgfSAudXAgeyBiYWNrZ3JvdW5kOiByZ2JhKDM0LDE5Nyw5NCwwLjE1KTsgY29sb3I6ICM0YWRlODA7IH0gLmRuIHsgYmFja2dyb3VuZDogcmdiYSgyMzksNjgsNjgsMC4xNSk7IGNvbG9yOiAjZjg3MTcxOyB9IC5mbGF0IHsgYmFja2dyb3VuZDogcmdiYSgyMzQsMTc5LDgsMC4xNSk7IGNvbG9yOiAjZmFjYzE1OyB9PC9zdHlsZT48L2hlYWQ+PGJvZHk+PGRpdiBjbGFzcz0iaGVhZGVyIj48aDE+VFFMIFNjcmVlbmVyIEJFSTwvaDE+PGJ1dHRvbiBjbGFzcz0iYnRuLXNtIiBpZD0iYnRuUmVmIiBvbmNsaWNrPSJyZWZyZXNoRGF0YSgpIj5VcGRhdGUgRGF0YTwvYnV0dG9uPjwvZGl2PjxkaXYgY2xhc3M9ImNvbnRhaW5lciI+PHRleHRhcmVhIGlkPSJmb3JtdWxhIj52YWx1ZSA+IDEwQiBhbmQgY2xvc2UgY3Jvc3NfdXAgc21hMjA8L3RleHRhcmVhPjxkaXYgY2xhc3M9ImZhdi1ib3giIGlkPSJmYXZMaXN0Ij48L2Rpdj48ZGl2IGlkPSJlcnIiIGNsYXNzPSJlcnJvciI+PC9kaXY+PGRpdiBjbGFzcz0iY2hpcHMiPjxidXR0b24gY2xhc3M9ImNoaXAiIG9uY2xpY2s9ImlucygnYW5kICcpIj5hbmQ8L2J1dHRvbj48YnV0dG9uIGNsYXNzPSJjaGlwIiBvbmNsaWNrPSJpbnMoJ29yICcpIj5vcjwvYnV0dG9uPjxidXR0b24gY2xhc3M9ImNoaXAiIG9uY2xpY2s9ImlucygnY3Jvc3NfdXAgJykiPmNyb3NzX3VwPC9idXR0b24+PGJ1dHRvbiBjbGFzcz0iY2hpcCIgb25jbGljaz0iaW5zKCdzbWEyMCcpIj5zbWEyMDwvYnV0dG9uPjxidXR0b24gY2xhc3M9ImNoaXAiIG9uY2xpY2s9ImlucygncnNpICcpIj5yc2k8L2J1dHRvbj48YnV0dG9uIGNsYXNzPSJjaGlwIiBvbmNsaWNrPSJpbnMoJ3ZhbHVlID4gMTBCIikiPnZhbHVlJmd0OzEwQjwvYnV0dG9uPjxidXR0b24gY2xhc3M9ImNoaXAiIG9uY2xpY2s9ImlucygnPiAnKSI+Jmd0OzwvYnV0dG9uPjxidXR0b24gY2xhc3M9ImNoaXAiIG9uY2xpY2s9ImlucygnPCAnKSI+Jmx0OzwvYnV0dG9uPjwvZGl2PjxkaXYgY2xhc3M9ImJ0bi1yb3ciPjxidXR0b24gY2xhc3M9ImJ0bi1ydW4iIGlkPSJidG5SdW4iIG9uY2xpY2s9InJ1blNjcmVlbmVyKCkiPkphbGFua2FuIFNjcmVlbmVyPC9idXR0b24+PGJ1dHRvbiBjbGFzcz0iYnRuLXNhdmUiIG9uY2xpY2s9InNhdmVGYXYoKSI+U2ltcGFuPC9idXR0b24+PC9kaXY+PGRpdiBjbGFzcz0ibWV0YSI+PHNwYW4gaWQ9ImNvdW50Ij5IYXNpbDogMCBzYWhhbTwvc3Bhbj48c3BhbiBpZD0ibXMiPjwvc3Bhbj48L2Rpdj48ZGl2IGlkPSJsaXN0Ij48L2Rpdj48L2Rpdj48c2NyaXB0PmZ1bmN0aW9uIGxvYWRGYXZzKCl7Y29uc3QgZmF2cz1KU09OLnBhcnNlKGxvY2FsU3RvcmFnZS5nZXRJdGVtKCJ0cWxfZmF2cyIpIHx8ICdbeyJuYW1lIjoiQnJlYWtvdXQgTUEyMCIsImYiOiJ2YWx1ZSA+IDEwQiBhbmQgY2xvc2UgY3Jvc3NfdXAgc21hMjAifSx7Im5hbWUiOiJSU0kgT3ZlcnNvbGQiLCJmIjoidmFsdWUgPiA1QiBhbmQgcnNpIHh1IDMwIn1dJyk7ZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoImZhdkxpc3QiKS5pbm5lckhUTUw9ZmF2cy5tYXAoKHgsaSk9PmA8c3BhbiBjbGFzcz0iZmF2LWNoaXAiIG9uY2xpY2s9InVzZUZhdigke2l9KSI+JHt4Lm5hbWV9PC9zcGFuPmApLmpvaW4oIiIpO3dpbmRvdy5fZmF2cz1mYXZzO31mdW5jdGlvbiB1c2VGYXYoaSl7ZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoImZvcm11bGEiKS52YWx1ZT13aW5kb3cuX2ZhdnNbaV0uZjt9ZnVuY3Rpb24gc2F2ZUZhdigpe2NvbnN0IGY9ZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoImZvcm11bGEiKS52YWx1ZS50cmltKCk7aWYoIWYpcmV0dXJuO2NvbnN0IG49cHJvbXB0KCJOYW1hIHJ1bXVzOiIpO2lmKCFuKXJldHVybjt3aW5kb3cuX2ZhdnMucHVzaCh7bmFtZTpuLGZ9KTtsb2NhbFN0b3JhZ2Uuc2V0SXRlbSgidHFsX2ZhdnMiLEpTT04uc3RyaW5naWZ5KHdpbmRvdy5fZmF2cykpO2xvYWRGYXZzKCk7fWZ1bmN0aW9uIGlucyh0KXtjb25zdCBlbD1kb2N1bWVudC5nZXRFbGVtZW50QnlJZCgicm11bGEiKTtlbC52YWx1ZSs9dDt9YXN5bmMgZnVuY3Rpb24gcnVuU2NyZWVuZXIoKXtjb25zdCBiPWRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCJidG5SdW4iKSxlcj1kb2N1bWVudC5nZXRFbGVtZW50QnlJZCgiZXJyIiksbHM9ZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoImxpc3QiKTtiLmRpc2FibGVkPXRydWU7Yi5pbm5lclRleHQ9Ik1lbWluZGFpLi4uIjtlci5pbm5lclRleHQ9IiI7dHJ5e2NvbnN0IHI9YXdhaXQgZmV0Y2goIi9hcGkvcnVuIix7bWV0aG9kOiJQT1NUIixoZWFkZXJzOnsiQ29udGVudC1UeXBlIjoiYXBwbGljYXRpb24vanNvbiJ9LGJvZHk6SlNPTi5zdHJpbmdpZnkoe2Zvcm11bGE6ZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoImZvcm11bGEiKS52YWx1ZX0pfSk7Y29uc3Qgaj1hd2FpdCByLmpzb24oKTtpZihqLnN0YXR1cz09PSJlcnJvciIpZXIuaW5uZXJUZXh0PWoubXNnO2Vsc2V7ZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoImNvdW50IikuaW5uZXJUZXh0PWBIYXNpbDogJHtqLmRhdGEubGVuZ3RofSBzYWhhbWA7ZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoIm1zIikuaW5uZXJUZXh0PWAke2oubXN9IG1zYDtsaXN0LmlubmVySFRNTD1qLmRhdGEubWFwKHM9Pntjb25zdCBjPXMuY2hnPjA/InVwIjoocy5jaGc8MD8iZG4iOiJmbGF0Iiksc2c9cy5jaGc+MD8iKyI6IiI7cmV0dXJuIGA8ZGl2IGNsYXNzPSJjYXJkIj48ZGl2PjxkaXYgY2xhc3M9ImNvZGUiPiR7cy5jb2RlfTwvZGl2PjxkaXYgY2xhc3M9InZhbCI+VmFsOiBScCAke3MudmFsfSBCPC9kaXY+PC9kaXY+PGRpdiBzdHlsZT0idGV4dC1hbGlnbjpyaWdodCI+PGRpdiBjbGFzcz0icHJpY2UiPiR7cy5jbG9zZS50b0xvY2FsZVN0cmluZygiaWQtSUQiKX08L2Rpdj48ZGl2IGNsYXNzPSJiYWRnZSAke2N9Ij4ke3NnfSR7cy5jaGd9JTwvZGl2PjwvZGl2PjwvZGl2PmA7fSkuam9pbigiIik7fX1jYXRjaChlKXtlci5pbm5lclRleHQ9IlNlcnZlciBzZWRhbmcgbWVtdWF0IGRhdGEsIHR1bmdndSAxNSBkZXRpay4iO31iLmRpc2FibGVkPWZhbHNlO2IuaW5uZXJUZXh0PSJKYWxhbmthbiBTY3JlZW5lciI7fWFzeW5jIGZ1bmN0aW9uIHJlZnJlc2hEYXRhKCl7Y29uc3QgYj1kb2N1bWVudC5nZXRFbGVtZW50QnlJZCgiYnRuUmVmIik7Yi5pbm5lclRleHQ9Ik1lbmd1bmR1aC4uLiI7Yi5kaXNhYmxlZD10cnVlO3RyeXtjb25zdCByPWF3YWl0IGZldGNoKCIvYXBpL3JlZnJlc2giLHttZXRob2Q6IlBPU1QifSk7Y29uc3Qgaj1hd2FpdCByLmpzb24oKTthbGVydChgRGF0YSAke2oudG90YWx9IHNhaGFtIGRpcGVyYmFydWkhYCk7fWNhdGNoKGUpe2FsZXJ0KCJHYWdhbCB1cGRhdGUuIik7fWIuaW5uZXJUZXh0PSJVcGRhdGUgRGF0YSI7Yi5kaXNhYmxlZD1mYWxzZTt9bG9hZEZhdnMoKTs8L3NjcmlwdD48L2JvZHk+PC9odG1sPg=="
)

@app.get("/", response_class=HTMLResponse)
def mobile_ui():
    return base64.b64decode(UI_B64).decode("utf-8")
