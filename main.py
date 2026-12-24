import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

MYT_TZ = ZoneInfo("Asia/Kuala_Lumpur")
UTC_TZ = timezone.utc

FOREX_LIST = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "USDCAD=X",
    "AUDUSD=X", "NZDUSD=X", "EURGBP=X", "EURJPY=X", "GBPJPY=X",
    "EURAUD=X", "EURCAD=X", "EURCHF=X", "AUDJPY=X", "CADJPY=X",
    "CHFJPY=X", "NZDJPY=X", "AUDCAD=X", "AUDCHF=X", "AUDNZD=X",
    "CADCHF=X", "GBPCHF=X", "GBPCAD=X", "GBPAUD=X", "GBPNZD=X",
]

FLAG_MAP = {
    "USD": "🇺🇸",
    "EUR": "🇪🇺",
    "GBP": "🇬🇧",
    "JPY": "🇯🇵",
    "AUD": "🇦🇺",
    "NZD": "🇳🇿",
    "CAD": "🇨🇦",
    "CHF": "🇨🇭",
    "CNY": "🇨🇳",
}

CSM_COLORS = {
    "USD": "#22c55e",
    "EUR": "#3b82f6",
    "GBP": "#f59e0b",
    "JPY": "#ef4444",
    "AUD": "#06b6d4",
    "NZD": "#a855f7",
    "CAD": "#ec4899",
    "CHF": "#eab308",
}

DEFAULT_LONG_1 = [
    {"tf": "1h", "left_ind": "EMA", "left_period": 20, "op": ">", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 1, "op": "Support on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
]
DEFAULT_SHORT_1 = [
    {"tf": "1h", "left_ind": "EMA", "left_period": 20, "op": "<", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
]
DEFAULT_LONG_2 = [
    {"tf": "4h", "left_ind": "EMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "RSI", "left_period": 14, "op": ">", "right_mode": "Fixed", "right_ind": "RSI", "right_period": 14, "fixed_val": 50.0},
]
DEFAULT_SHORT_2 = [
    {"tf": "4h", "left_ind": "EMA", "left_period": 50, "op": "<", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "RSI", "left_period": 14, "op": "<", "right_mode": "Fixed", "right_ind": "RSI", "right_period": 14, "fixed_val": 50.0},
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAL_DISK_CACHE = os.path.join(BASE_DIR, ".eco_cache.json")

app = FastAPI(title="Forex Multi-Timeframe Screener")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

_CACHE: Dict[str, Dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()
_ECO_BACKOFF_UNTIL = 0.0
_ECO_ALERT_CFG: Dict[str, Any] = {
    "enabled": False,
    "webhook_url": "",
    "impacts": ["Holiday", "Low", "Medium", "High"],
}


def get_cache(key: str, ttl_seconds: int) -> Any:
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if not item:
            return None
        if time.time() - item["ts"] > ttl_seconds:
            return None
        return item["val"]


def set_cache(key: str, val: Any) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = {"ts": time.time(), "val": val}


def _load_disk_calendar() -> Dict[str, Any] | None:
    try:
        if os.path.exists(CAL_DISK_CACHE):
            with open(CAL_DISK_CACHE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and data.get("events"):
                    return data
    except Exception:
        pass
    return None


def _save_disk_calendar(data: Dict[str, Any]) -> None:
    try:
        with open(CAL_DISK_CACHE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:
        pass


def _clean_calendar_url(raw: str) -> str:
    s = (raw or "").strip().strip('"').strip("'")
    m = re.search(r"\((https?://[^)\s]+)\)", s)
    if m:
        s = m.group(1)
    else:
        m2 = re.search(r"https?://[^\s\]\)>\"']+", s)
        if m2:
            s = m2.group(0)
    return s.strip()


def check_rule(df: pd.DataFrame, rule: Dict[str, Any]) -> bool:
    if df is None or len(df) < 30:
        return False
    close = df["Close"].astype(float)
    op_name = rule.get("op", ">")

    def series_for(ind: str, period: int) -> pd.Series:
        p = max(1, int(period or 1))
        if ind == "EMA":
            return close.ewm(span=p, adjust=False).mean()
        if ind == "SMA":
            return close.rolling(p).mean()
        if ind == "RSI":
            delta = close.diff()
            gain = delta.clip(lower=0).rolling(p).mean()
            loss = (-delta.clip(upper=0)).rolling(p).mean().replace(0, np.nan)
            rs = gain / loss
            return 100 - (100 / (1 + rs))
        return close

    left = series_for(rule.get("left_ind", "Price (Close)"), rule.get("left_period", 1))
    if rule.get("right_mode") == "Fixed":
        right = pd.Series(float(rule.get("fixed_val", 0.0)), index=df.index)
    else:
        right = series_for(rule.get("right_ind", "EMA"), rule.get("right_period", 20))

    l_now, l_prev = float(left.iloc[-1]), float(left.iloc[-2])
    r_now, r_prev = float(right.iloc[-1]), float(right.iloc[-2])
    if any(np.isnan(x) for x in (l_now, l_prev, r_now, r_prev)):
        return False

    if op_name == ">":
        return l_now > r_now
    if op_name == "<":
        return l_now < r_now
    if op_name == "Crosses Above":
        return l_prev <= r_prev and l_now > r_now
    if op_name == "Crosses Below":
        return l_prev >= r_prev and l_now < r_now
    if op_name in ("Price Support On (Bounce / Touch)", "Support on EMA 20", "Previously Tested Support"):
        low_now = float(df["Low"].iloc[-1])
        return low_now <= r_now * 1.0015 and close.iloc[-1] >= r_now * 0.9985
    if op_name == "Support on EMA 6 / EMA 18":
        ema6 = float(close.ewm(span=6, adjust=False).mean().iloc[-1])
        ema18 = float(close.ewm(span=18, adjust=False).mean().iloc[-1])
        low_now = float(df["Low"].iloc[-1])
        return (abs(low_now - ema6) / max(ema6, 1e-9) < 0.002) or (abs(low_now - ema18) / max(ema18, 1e-9) < 0.002)
    if op_name in ("Rejected by Resistance", "Rejected on EMA 20", "Previously Tested Resistance"):
        high_now = float(df["High"].iloc[-1])
        return high_now >= r_now * 0.9985 and close.iloc[-1] <= r_now * 1.0015
    if op_name == "Rejected on EMA 6 / EMA 18":
        ema6 = float(close.ewm(span=6, adjust=False).mean().iloc[-1])
        ema18 = float(close.ewm(span=18, adjust=False).mean().iloc[-1])
        high_now = float(df["High"].iloc[-1])
        return (abs(high_now - ema6) / max(ema6, 1e-9) < 0.002) or (abs(high_now - ema18) / max(ema18, 1e-9) < 0.002)
    return False


def fetch_tf_data(tickers: List[str], tf: str) -> Dict[str, pd.DataFrame]:
    tf_map = {
        "15m": ("5d", "15m"),
        "30m": ("10d", "30m"),
        "1h": ("30d", "1h"),
        "4h": ("90d", "1h"),
        "1d": ("1y", "1d"),
        "1wk": ("3y", "1wk"),
    }
    period, interval = tf_map.get(tf, ("30d", "1h"))
    cache_key = f"tf_{tf}_{','.join(sorted(set(tickers)))}"
    cached = get_cache(cache_key, 120)
    if cached is not None:
        return cached

    result: Dict[str, pd.DataFrame] = {}
    unique_tickers = list(dict.fromkeys(tickers))
    try:
        raw = yf.download(
            tickers=unique_tickers,
            period=period,
            interval=interval,
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
        if raw is not None and not raw.empty:
            if len(unique_tickers) == 1:
                tk = unique_tickers[0]
                df = raw.dropna(how="all")
                if not df.empty:
                    result[tk] = extract_sym_df(df, tf)
            else:
                for tk in unique_tickers:
                    if tk in raw.columns.get_level_values(0):
                        df = raw[tk].dropna(how="all")
                        if not df.empty:
                            result[tk] = extract_sym_df(df, tf)
    except Exception:
        pass

    set_cache(cache_key, result)
    return result


def extract_sym_df(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(-1)
    out = out.dropna(subset=["Close"])
    if tf == "4h" and len(out) >= 4:
        agg = out.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna(subset=["Close"])
        if not agg.empty:
            out = agg
    return out


def compute_csm() -> Dict[str, Any]:
    cached = get_cache("csm_payload", 60)
    if cached:
        return cached

    currencies = ["USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"]
    tf_specs = {"M15": "15m", "H1": "1h", "H4": "4h", "D1": "1d"}
    matrix: Dict[str, Dict[str, float]] = {c: {} for c in currencies}
    curves: Dict[str, Any] = {}

    for label, tf in tf_specs.items():
        data = fetch_tf_data(FOREX_LIST, tf)
        scores = {c: 50.0 for c in currencies}
        series_map: Dict[str, List[float]] = {c: [] for c in currencies}
        timestamps: List[str] = []

        sample_idx = None
        for _, df in data.items():
            if len(df) >= 25:
                sample_idx = df.index[-24:]
                break
        if sample_idx is not None:
            timestamps = [
                pd.Timestamp(t).tz_localize(UTC_TZ).astimezone(MYT_TZ).strftime("%m/%d %I:%M %p")
                if getattr(pd.Timestamp(t), "tzinfo", None) is None
                else pd.Timestamp(t).astimezone(MYT_TZ).strftime("%m/%d %I:%M %p")
                for t in sample_idx
            ]

        deltas = {c: 0.0 for c in currencies}
        series_deltas = {c: np.zeros(len(timestamps), dtype=float) for c in currencies}
        count_used = 0

        for tk, df in data.items():
            pair = tk.replace("=X", "")
            if len(pair) != 6 or len(df) < 25:
                continue
            base, quote = pair[:3], pair[3:]
            if base not in deltas or quote not in deltas:
                continue
            close = df["Close"].astype(float)
            pct = close.pct_change().fillna(0.0)
            mom = float(pct.tail(12).sum() * 1000.0)
            deltas[base] += mom
            deltas[quote] -= mom
            count_used += 1

            if len(timestamps) > 0:
                tail_pct = pct.tail(len(timestamps)).cumsum().to_numpy() * 1000.0
                if len(tail_pct) == len(timestamps):
                    series_deltas[base] += tail_pct
                    series_deltas[quote] -= tail_pct

        denom = max(count_used, 1)
        for c in currencies:
            val = float(np.clip(50.0 + (deltas[c] / denom) * 18.0, 20.0, 80.0))
            scores[c] = round(val, 2)
            matrix[c][label] = scores[c]
            if len(timestamps) > 0:
                arr = np.clip(50.0 + (series_deltas[c] / denom) * 18.0, 20.0, 80.0)
                series_map[c] = [round(float(x), 2) for x in arr]

        curves[label] = {"timestamps": timestamps, "series": series_map}

    payload = {
        "updated_at": datetime.now(MYT_TZ).strftime("%Y-%m-%d %I:%M:%S %p MYT"),
        "matrix": matrix,
        "curves": curves,
        "colors": CSM_COLORS,
    }
    set_cache("csm_payload", payload)
    return payload


@app.get("/health")
async def health():
    return JSONResponse({"ok": True, "ts": datetime.now(MYT_TZ).isoformat()})


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    context = {
        "request": request,
        "default_long_1": json.dumps(DEFAULT_LONG_1),
        "default_short_1": json.dumps(DEFAULT_SHORT_1),
        "default_long_2": json.dumps(DEFAULT_LONG_2),
        "default_short_2": json.dumps(DEFAULT_SHORT_2),
        "forex_list": json.dumps(FOREX_LIST),
    }
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/api/csm")
async def api_csm(force: bool = False):
    if force:
        with _CACHE_LOCK:
            _CACHE.pop("csm_payload", None)
    return JSONResponse(compute_csm())


@app.get("/api/pair-rate")
async def api_pair_rate(pair: str = "EURUSD"):
    pair = pair.upper().replace("=X", "")
    cache_key = f"rate_{pair}"
    cached = get_cache(cache_key, 30)
    if cached:
        return JSONResponse(cached)

    ticker = f"{pair}=X"
    data = fetch_tf_data([ticker], "15m")
    df = data.get(ticker)
    price = float(df["Close"].iloc[-1]) if (df is not None and not df.empty) else 1.0

    quote = pair[3:] if len(pair) == 6 else "USD"
    q_to_usd = 1.0
    if quote != "USD":
        direct_tk = f"{quote}USD=X"
        inv_tk = f"USD{quote}=X"
        q_data = fetch_tf_data([direct_tk, inv_tk], "15m")
        if direct_tk in q_data and not q_data[direct_tk].empty:
            q_to_usd = float(q_data[direct_tk]["Close"].iloc[-1])
        elif inv_tk in q_data and not q_data[inv_tk].empty:
            inv_p = float(q_data[inv_tk]["Close"].iloc[-1])
            q_to_usd = (1.0 / inv_p) if inv_p else 1.0

    payload = {"pair": pair, "price": price, "q_to_usd": q_to_usd}
    set_cache(cache_key, payload)
    return JSONResponse(payload)


def _fetch_ff_json(url: str) -> List[Dict[str, Any]]:
    r = requests.get(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json,text/plain,*/*",
        },
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else []


def _normalize_events(raw_list: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for item in raw_list:
        dt_str = item.get("date", "")
        try:
            dt_obj = datetime.fromisoformat(str(dt_str).replace("Z", "+00:00")).astimezone(MYT_TZ)
        except Exception:
            continue
        ccy = (item.get("country") or "ALL").upper()
        ev = {
            "title": item.get("title", ""),
            "country": ccy,
            "flag": FLAG_MAP.get(ccy, "🌐"),
            "ts_ms": int(dt_obj.timestamp() * 1000),
            "day_key": dt_obj.strftime("%Y-%m-%d"),
            "time_12h": dt_obj.strftime("%I:%M %p %d/%m"),
            "impact": item.get("impact", "Low"),
            "forecast": item.get("forecast") or "-",
            "actual": item.get("actual") or "-",
            "previous": item.get("previous") or "-",
        }
        out[f"{ev['ts_ms']}_{ev['country']}_{ev['title']}"] = ev
    return out


@app.get("/api/calendar")
async def api_calendar(force: bool = False):
    global _ECO_BACKOFF_UNTIL
    now_ts = time.time()

    if not force or now_ts < _ECO_BACKOFF_UNTIL:
        cached = get_cache("eco_cal", 1800)
        if cached and cached.get("events"):
            return JSONResponse(cached)
        disk_cached = _load_disk_calendar()
        if disk_cached:
            return JSONResponse(disk_cached)

    merged: Dict[str, Dict[str, Any]] = {}
    primary_err = ""
    source_used = ""

    custom_url = _clean_calendar_url(os.getenv("ECO_CALENDAR_URL", ""))
    if custom_url and "<" not in custom_url and ">" not in custom_url:
        try:
            merged.update(_normalize_events(_fetch_ff_json(custom_url)))
            if merged:
                source_used = custom_url
        except Exception as e:
            primary_err = f"custom: {e}"

    if not merged and now_ts >= _ECO_BACKOFF_UNTIL:
        try:
            merged.update(_normalize_events(_fetch_ff_json("https://nfs.faireconomy.media/ff_calendar_thisweek.json")))
            if merged:
                source_used = "nfs.faireconomy.media"
        except Exception as e:
            primary_err = f"thisweek: {e}"
            if "429" in str(e):
                _ECO_BACKOFF_UNTIL = time.time() + 1800

    fallback_urls = [
        "https://raw.githubusercontent.com/tehsquetzal/economic-calendar/main/ff_calendar_thisweek.json",
        "https://cdn.jsdelivr.net/gh/tehsquetzal/economic-calendar@main/ff_calendar_thisweek.json",
    ]
    if not merged:
        for fb_url in fallback_urls:
            try:
                events_fb = _normalize_events(_fetch_ff_json(fb_url))
                if events_fb:
                    merged.update(events_fb)
                    source_used = fb_url
                    break
            except Exception:
                continue

    if merged and source_used == "nfs.faireconomy.media" and now_ts >= _ECO_BACKOFF_UNTIL:
        try:
            merged.update(_normalize_events(_fetch_ff_json("https://nfs.faireconomy.media/ff_calendar_nextweek.json")))
        except Exception:
            pass

    if merged:
        events = sorted(merged.values(), key=lambda x: x["ts_ms"])
        res = {"events": events, "source": source_used}
        set_cache("eco_cal", res)
        _save_disk_calendar(res)
        return JSONResponse(res)

    old = _CACHE.get("eco_cal")
    if old and old.get("val", {}).get("events"):
        return JSONResponse(old["val"])

    disk_cached = _load_disk_calendar()
    if disk_cached:
        return JSONResponse(disk_cached)

    wait_sec = max(0, int(_ECO_BACKOFF_UNTIL - time.time()))
    err_msg = primary_err or "Failed to fetch Forex Factory calendar"
    if wait_sec > 0:
        err_msg += f" (Cooling down {wait_sec}s; set ECO_CALENDAR_URL env var for custom feed)"

    return JSONResponse(
        {
            "events": [],
            "error": err_msg,
        },
        status_code=200,
    )


@app.post("/api/calendar/alerts-config")
async def api_calendar_alerts_config(payload: Dict[str, Any]):
    _ECO_ALERT_CFG["enabled"] = bool(payload.get("enabled", False))
    _ECO_ALERT_CFG["webhook_url"] = str(payload.get("webhook_url", "")).strip()
    impacts = payload.get("impacts")
    if isinstance(impacts, list):
        _ECO_ALERT_CFG["impacts"] = impacts
    return JSONResponse({"ok": True, "config": _ECO_ALERT_CFG})


@app.get("/api/chart")
async def api_chart(ticker: str, tf: str = "1h"):
    data = fetch_tf_data([ticker], tf)
    df = data.get(ticker)
    if df is None or df.empty:
        return JSONResponse({"error": "No data"}, status_code=404)

    tail = df.tail(140)
    close = tail["Close"].astype(float)
    timestamps = [
        pd.Timestamp(t).tz_localize(UTC_TZ).astimezone(MYT_TZ).strftime("%m/%d %I:%M %p")
        if getattr(pd.Timestamp(t), "tzinfo", None) is None
        else pd.Timestamp(t).astimezone(MYT_TZ).strftime("%m/%d %I:%M %p")
        for t in tail.index
    ]

    return JSONResponse({
        "timestamps": timestamps,
        "open": [round(float(x), 5) for x in tail["Open"]],
        "high": [round(float(x), 5) for x in tail["High"]],
        "low": [round(float(x), 5) for x in tail["Low"]],
        "close": [round(float(x), 5) for x in close],
        "ema6": [round(float(x), 5) for x in close.ewm(span=6, adjust=False).mean()],
        "ema18": [round(float(x), 5) for x in close.ewm(span=18, adjust=False).mean()],
        "ema20": [round(float(x), 5) for x in close.ewm(span=20, adjust=False).mean()],
        "ema50": [round(float(x), 5) for x in close.ewm(span=50, adjust=False).mean()],
        "sma200": [round(float(x), 5) for x in close.rolling(200, min_periods=1).mean()],
    })


@app.post("/api/scan")
async def api_scan(payload: Dict[str, Any]):
    custom_raw = str(payload.get("custom_tickers", "") or "")
    custom_list = [
        t.strip().upper() if t.strip().upper().endswith("=X") else f"{t.strip().upper()}=X"
        for t in custom_raw.split(",")
        if t.strip()
    ]
    tickers = list(dict.fromkeys(FOREX_LIST + custom_list))

    long_rules = payload.get("long_rules") or []
    short_rules = payload.get("short_rules") or []
    run_long = bool(payload.get("run_long", True))
    run_short = bool(payload.get("run_short", True))

    needed_tfs = set()
    if run_long:
        for r in long_rules:
            needed_tfs.add(r.get("tf", "15m"))
    if run_short:
        for r in short_rules:
            needed_tfs.add(r.get("tf", "15m"))
    if not needed_tfs:
        needed_tfs.add(payload.get("chart_tf", "1h"))

    tf_frames: Dict[str, Dict[str, pd.DataFrame]] = {
        tf: fetch_tf_data(tickers, tf) for tf in needed_tfs
    }

    long_matches = []
    short_matches = []

    for tk in tickers:
        last_price = None
        for tf in needed_tfs:
            df = tf_frames.get(tf, {}).get(tk)
            if df is not None and not df.empty:
                last_price = round(float(df["Close"].iloc[-1]), 5)
                break
        if last_price is None:
            continue

        if run_long and long_rules:
            if all(check_rule(tf_frames.get(r.get("tf", "15m"), {}).get(tk), r) for r in long_rules):
                long_matches.append({"Ticker": tk, "Last Price": last_price})

        if run_short and short_rules:
            if all(check_rule(tf_frames.get(r.get("tf", "15m"), {}).get(tk), r) for r in short_rules):
                short_matches.append({"Ticker": tk, "Last Price": last_price})

    webhook_url = str(payload.get("webhook_url", "") or "").strip()
    push_mode = str(payload.get("push_mode", "") or "")
    if webhook_url and push_mode in ("5m", "30m"):
        prev_long = set(payload.get("prev_sent_long") or [])
        prev_short = set(payload.get("prev_sent_short") or [])
        send_long = [x["Ticker"] for x in long_matches if push_mode == "30m" or x["Ticker"] not in prev_long]
        send_short = [x["Ticker"] for x in short_matches if push_mode == "30m" or x["Ticker"] not in prev_short]
        if send_long or send_short:
            try:
                msg = (
                    f"**Screener {payload.get('screener_num', 1)} ({push_mode})**\n"
                    f"LONG: {', '.join(t.replace('=X', '') for t in send_long) or '-'}\n"
                    f"SHORT: {', '.join(t.replace('=X', '') for t in send_short) or '-'}"
                )
                requests.post(webhook_url, json={"content": msg}, timeout=10)
            except Exception:
                pass

    return JSONResponse({
        "scanned_at": datetime.now(MYT_TZ).strftime("%I:%M:%S %p MYT"),
        "LONG": long_matches,
        "SHORT": short_matches,
    })
