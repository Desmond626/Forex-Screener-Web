import io
import json
import os
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

app = FastAPI(title="Forex Multi-Timeframe Screener")
templates = Jinja2Templates(directory="templates")

MYT_TZ = ZoneInfo("Asia/Kuala_Lumpur")

CURRENCIES = ["EUR", "USD", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"]
CURRENCY_COLORS = {
    "EUR": "#2962FF", "USD": "#F23645", "GBP": "#00BCD4", "JPY": "#E040FB",
    "AUD": "#FF9800", "NZD": "#9C27B0", "CAD": "#4CAF50", "CHF": "#81C784"
}
FLAG_MAP = {
    "USD": "🇺🇸", "EUR": "🇪🇺", "GBP": "🇬🇧", "JPY": "🇯🇵",
    "AUD": "🇦🇺", "NZD": "🇳🇿", "CAD": "🇨🇦", "CHF": "🇨🇭",
    "CNY": "🇨🇳", "ALL": "🌐"
}
STRENGTH_PAIRS = [
    "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "USDCAD=X", "USDCHF=X", "USDJPY=X",
    "EURGBP=X", "EURJPY=X", "EURCHF=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
    "GBPJPY=X", "GBPCHF=X", "GBPAUD=X", "GBPCAD=X", "GBPNZD=X",
    "AUDJPY=X", "AUDCAD=X", "AUDCHF=X", "AUDNZD=X",
    "NZDJPY=X", "NZDCAD=X", "NZDCHF=X", "CADJPY=X", "CADCHF=X", "CHFJPY=X"
]
FOREX_LIST = STRENGTH_PAIRS[:]

DEFAULT_LONG_RULES_1 = [
    {"tf": "15m", "left_ind": "EMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 2, "op": "Previously Tested Support", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 6, "op": ">", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 18, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 18, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 6, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 18, "fixed_val": 0.0},
]

DEFAULT_SHORT_RULES_1 = [
    {"tf": "15m", "left_ind": "EMA", "left_period": 50, "op": "<", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected by Resistance", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "15m", "left_ind": "Price (Close)", "left_period": 2, "op": "Previously Tested Support", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 6, "op": "<", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 18, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 18, "op": "<", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected on EMA 6 / EMA 18", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 6, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected on EMA 6 / EMA 18", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 18, "fixed_val": 0.0},
]

DEFAULT_LONG_RULES_2 = [
    {"tf": "30m", "left_ind": "EMA", "left_period": 50, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Support on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Price Support On (Bounce / Touch)", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 6, "op": ">", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 20, "op": ">", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Support on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
]

DEFAULT_SHORT_RULES_2 = [
    {"tf": "30m", "left_ind": "EMA", "left_period": 50, "op": "<", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected by Resistance", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "30m", "left_ind": "Price (Close)", "left_period": 1, "op": "Previously Tested Resistance", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 50, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 6, "op": "<", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "EMA", "left_period": 20, "op": "<", "right_mode": "Indicator", "right_ind": "SMA", "right_period": 200, "fixed_val": 0.0},
    {"tf": "1h", "left_ind": "Price (Close)", "left_period": 1, "op": "Rejected on EMA 20", "right_mode": "Indicator", "right_ind": "EMA", "right_period": 20, "fixed_val": 0.0},
]

_CACHE: Dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()
_SENT_ECO_ALERTS = set()

_ECO_ALERT_CFG = {
    "enabled": os.environ.get("ECO_DISCORD_ENABLED", "false").lower() in ("1", "true", "yes", "on"),
    "webhook_url": os.environ.get("ECO_DISCORD_WEBHOOK", "").strip(),
    "impacts": ["Holiday", "Low", "Medium", "High"],
}


def get_cache(key: str, ttl: int):
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if entry and (time.time() - entry["ts"] < ttl):
            return entry["val"]
    return None


def set_cache(key: str, val: Any):
    with _CACHE_LOCK:
        _CACHE[key] = {"ts": time.time(), "val": val}


def now_myt() -> datetime:
    return datetime.now(MYT_TZ)


def to_myt_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    dt_idx = pd.to_datetime(out.index)
    if getattr(dt_idx, "tz", None) is None:
        out.index = dt_idx.tz_localize("UTC").tz_convert(MYT_TZ)
    else:
        out.index = dt_idx.tz_convert(MYT_TZ)
    return out


def calc_rsi_series(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))


def compute_csm():
    cached = get_cache("csm_data", 30)
    if cached:
        return cached

    df_15m = yf.download(STRENGTH_PAIRS, period="5d", interval="15m", group_by="ticker", threads=True, progress=False)
    df_1h = yf.download(STRENGTH_PAIRS, period="2mo", interval="1h", group_by="ticker", threads=True, progress=False)
    tf_scores = {c: {"M15": [], "H1": [], "H4": [], "D1": []} for c in CURRENCIES}
    hist_curves = {tf: {c: [] for c in CURRENCIES} for tf in ["M15", "H1", "H4", "D1"]}

    for pair in STRENGTH_PAIRS:
        base, quote = pair[:3], pair[3:6]
        if isinstance(df_15m.columns, pd.MultiIndex) and pair in df_15m.columns.get_level_values(0):
            c15 = to_myt_df(df_15m[pair])["Close"].dropna()
            if len(c15) > 30:
                r15 = calc_rsi_series(c15, 14).dropna()
                if len(r15) >= 40:
                    v = float(r15.iloc[-1])
                    tf_scores[base]["M15"].append(v)
                    tf_scores[quote]["M15"].append(100.0 - v)
                    hist_curves["M15"][base].append(r15.iloc[-48:])
                    hist_curves["M15"][quote].append(100.0 - r15.iloc[-48:])

        if isinstance(df_1h.columns, pd.MultiIndex) and pair in df_1h.columns.get_level_values(0):
            c1h = to_myt_df(df_1h[pair])["Close"].dropna()
            for tf_name, ser, bars in [
                ("H1", c1h, 48),
                ("H4", c1h.resample("4h").last().dropna(), 40),
                ("D1", c1h.resample("1D").last().dropna(), 30),
            ]:
                if len(ser) > 16:
                    r = calc_rsi_series(ser, 14).dropna()
                    if len(r) >= 20:
                        v = float(r.iloc[-1])
                        tf_scores[base][tf_name].append(v)
                        tf_scores[quote][tf_name].append(100.0 - v)
                        if len(r) >= bars:
                            hist_curves[tf_name][base].append(r.iloc[-bars:])
                            hist_curves[tf_name][quote].append(100.0 - r.iloc[-bars:])

    matrix = {
        c: {tf: round(float(np.mean(tf_scores[c][tf])), 2) if tf_scores[c][tf] else 50.0 for tf in ["M15", "H1", "H4", "D1"]}
        for c in CURRENCIES
    }

    curves_out = {}
    for tf in ["M15", "H1", "H4", "D1"]:
        cols = {c: pd.concat(hist_curves[tf][c], axis=1).mean(axis=1).round(2) for c in CURRENCIES if hist_curves[tf][c]}
        if cols:
            df_c = pd.DataFrame(cols).dropna()
            curves_out[tf] = {
                "timestamps": [ts.strftime("%m-%d %H:%M") for ts in df_c.index],
                "series": {c: df_c[c].tolist() for c in df_c.columns},
            }
        else:
            curves_out[tf] = {"timestamps": [], "series": {}}

    res = {"matrix": matrix, "curves": curves_out, "colors": CURRENCY_COLORS, "updated_at": now_myt().strftime("%H:%M:%S MYT")}
    set_cache("csm_data", res)
    return res


def compute_ind(df, ind, period):
    c = df["Close"]
    if ind == "Price (Close)":
        return c
    if ind == "EMA":
        return c.ewm(span=period, adjust=False).mean()
    if ind == "SMA":
        return c.rolling(window=period).mean()
    if ind == "RSI":
        return calc_rsi_series(c, period)
    return c


def check_rule(df, r):
    sl = compute_ind(df, r["left_ind"], int(r["left_period"])).dropna()
    if len(sl) < 3:
        return False
    cl, pl = float(sl.iloc[-1]), float(sl.iloc[-2])
    op = r["op"]
    cc, ch, clo = float(df["Close"].iloc[-1]), float(df["High"].iloc[-1]), float(df["Low"].iloc[-1])

    if op == "Price Support On (Bounce / Touch)":
        sma = compute_ind(df, r["right_ind"], int(r["right_period"])).dropna()
        if len(sma) < 3:
            return False
        mv = float(sma.iloc[-1])
        return bool((clo <= mv * 1.0015 and cc >= mv) or (0.0 <= (cc - mv) / mv * 100 <= 0.35))

    if op == "Previously Tested Support":
        sma = compute_ind(df, r["right_ind"], int(r["right_period"])).dropna()
        if len(sma) < 10:
            return False
        win_l = df["Low"].iloc[-15:-1]
        win_m = sma.reindex(win_l.index).dropna()
        if win_m.empty:
            return False
        aligned_l = win_l.reindex(win_m.index)
        return bool(((aligned_l <= win_m * 1.002) & (df["Close"].reindex(win_m.index) >= win_m * 0.998)).any())

    if op == "Support on EMA 6 / EMA 18":
        e6 = df["Close"].ewm(span=6, adjust=False).mean()
        e18 = df["Close"].ewm(span=18, adjust=False).mean()
        m6, m18 = float(e6.iloc[-1]), float(e18.iloc[-1])
        ok6 = (clo <= m6 * 1.002 and cc >= m6 * 0.999) or (0.0 <= (cc - m6) / m6 * 100 <= 0.25)
        ok18 = (clo <= m18 * 1.002 and cc >= m18 * 0.999) or (0.0 <= (cc - m18) / m18 * 100 <= 0.25)
        return bool(ok6 or ok18)

    if op == "Support on EMA 20":
        e20 = df["Close"].ewm(span=20, adjust=False).mean()
        m20 = float(e20.iloc[-1])
        return bool((clo <= m20 * 1.002 and cc >= m20 * 0.999) or (0.0 <= (cc - m20) / m20 * 100 <= 0.25))

    if op == "Rejected by Resistance":
        sma = compute_ind(df, r["right_ind"], int(r["right_period"])).dropna()
        if len(sma) < 3:
            return False
        mv = float(sma.iloc[-1])
        return bool((ch >= mv * 0.9985 and cc <= mv * 1.001) or (-0.35 <= (cc - mv) / mv * 100 <= 0.0))

    if op == "Previously Tested Resistance":
        sma = compute_ind(df, r["right_ind"], int(r["right_period"])).dropna()
        if len(sma) < 10:
            return False
        win_h = df["High"].iloc[-15:-1]
        win_m = sma.reindex(win_h.index).dropna()
        if win_m.empty:
            return False
        aligned_h = win_h.reindex(win_m.index)
        return bool(((aligned_h >= win_m * 0.998) & (df["Close"].reindex(win_m.index) <= win_m * 1.002)).any())

    if op == "Rejected on EMA 6 / EMA 18":
        e6 = df["Close"].ewm(span=6, adjust=False).mean()
        e18 = df["Close"].ewm(span=18, adjust=False).mean()
        m6, m18 = float(e6.iloc[-1]), float(e18.iloc[-1])
        ok6 = (ch >= m6 * 0.998 and cc <= m6 * 1.001) or (-0.25 <= (cc - m6) / m6 * 100 <= 0.0)
        ok18 = (ch >= m18 * 0.998 and cc <= m18 * 1.001) or (-0.25 <= (cc - m18) / m18 * 100 <= 0.0)
        return bool(ok6 or ok18)

    if op == "Rejected on EMA 20":
        e20 = df["Close"].ewm(span=20, adjust=False).mean()
        m20 = float(e20.iloc[-1])
        return bool((ch >= m20 * 0.998 and cc <= m20 * 1.001) or (-0.25 <= (cc - m20) / m20 * 100 <= 0.0))

    if r["right_mode"] == "Fixed Value":
        t = float(r["fixed_val"])
        ops = {">": cl > t, "<": cl < t, "Crosses Above": pl <= t and cl > t, "Crosses Below": pl >= t and cl < t}
        return bool(ops.get(op, False))

    sr = compute_ind(df, r["right_ind"], int(r["right_period"])).dropna()
    if len(sr) < 3:
        return False
    cr, pr = float(sr.iloc[-1]), float(sr.iloc[-2])
    ops = {">": cl > cr, "<": cl < cr, "Crosses Above": pl <= pr and cl > cr, "Crosses Below": pl >= pr and cl < cr}
    return bool(ops.get(op, False))


def fetch_tf_data(tickers, tf):
    p_map = {"15m": ("1mo", "15m", False), "30m": ("1mo", "30m", False), "1h": ("2mo", "1h", False), "4h": ("6mo", "1h", True), "1d": ("1y", "1d", False), "1wk": ("5y", "1wk", False)}
    p, iv, r4 = p_map.get(tf, ("3mo", "1h", False))
    return yf.download(tickers, period=p, interval=iv, group_by="ticker", threads=True, progress=False), r4


def extract_sym_df(raw, sym, resample_4h=False):
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if sym in raw.columns.get_level_values(0):
            df_s = raw[sym].copy()
        elif sym in raw.columns.get_level_values(1):
            df_s = raw.xs(sym, axis=1, level=1).copy()
        else:
            df_s = raw.copy()
            df_s.columns = df_s.columns.get_level_values(0)
    else:
        df_s = raw.copy()
    if isinstance(df_s.columns, pd.MultiIndex):
        df_s.columns = df_s.columns.get_level_values(0)
    if "Close" not in df_s.columns:
        return pd.DataFrame()
    df_s = df_s.dropna(subset=["Close"])
    if resample_4h and not df_s.empty:
        df_s = df_s.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return to_myt_df(df_s)


def build_csm_discord_snapshot(csm_data, tf_label):
    matrix = csm_data["matrix"]
    curve_obj = csm_data["curves"].get(tf_label, {})
    fig, (ax_tbl, ax_line) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.8]}, facecolor="#131722")
    fig.suptitle(f"Currency Strength Meter (M15 · H1 · H4 · D1) | Curve: {tf_label} · MYT", color="white", fontsize=13, fontweight="bold")
    ax_tbl.axis("off")
    cell_text = [[c] + [f"{matrix[c][tf]:.2f}" for tf in ["M15", "H1", "H4", "D1"]] for c in CURRENCIES]
    cell_colors = []
    for c in CURRENCIES:
        row_c = ["#1e222d"]
        for tf in ["M15", "H1", "H4", "D1"]:
            v = matrix[c][tf]
            row_c.append("#0d7a5f" if v >= 60 else ("#8c9e2a" if v >= 52 else ("#c28e1d" if v >= 45 else "#b81d38")))
        cell_colors.append(row_c)
    tbl = ax_tbl.table(cellText=cell_text, colLabels=["Currency", "M15", "H1", "H4", "D1"], cellColours=cell_colors, colColours=["#1e222d"] * 5, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.45)
    for (_, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#2a2e39")
        cell.get_text().set_color("white")

    ax_line.set_facecolor("#131722")
    series = curve_obj.get("series", {})
    n_pts = len(curve_obj.get("timestamps", []))
    if n_pts > 0 and series:
        x_vals = np.arange(n_pts)
        sorted_c = sorted({c: float(vals[-1]) for c, vals in series.items() if vals}.items(), key=lambda x: x[1], reverse=True)
        prev_y = 999.0
        for c, val in sorted_c:
            clr = CURRENCY_COLORS.get(c, "#FFFFFF")
            ax_line.plot(x_vals, series[c], color=clr, linewidth=2)
            adj_y = min(val, prev_y - 2.3)
            prev_y = adj_y
            ax_line.text(n_pts - 0.5, adj_y, f" {c} {val:.2f}", color=clr, fontsize=9.5, fontweight="bold", va="center")
    ax_line.set_xlim(0, n_pts + 7)
    ax_line.set_ylim(20, 80)
    ax_line.grid(True, color="#2a2e39", linestyle="--", linewidth=0.6)
    ax_line.tick_params(colors="#d1d4dc", labelsize=8)
    for spine in ax_line.spines.values():
        spine.set_color("#2a2e39")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=160, facecolor="#131722")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_mpf_candle_png(sym, df_c, tf_label, last_p, mas_to_show, side_tag, screener_num):
    df_p = df_c.tail(80).copy()
    clean_name = sym.replace("=X", "")
    add_plots = []
    ma_defs = {
        "EMA 6": (df_c["Close"].ewm(span=6, adjust=False).mean(), "#00E5FF"),
        "EMA 18": (df_c["Close"].ewm(span=18, adjust=False).mean(), "#2962FF"),
        "EMA 20": (df_c["Close"].ewm(span=20, adjust=False).mean(), "#AB47BC"),
        "EMA 50": (df_c["Close"].ewm(span=50, adjust=False).mean(), "#FF9800"),
        "SMA 200": (df_c["Close"].rolling(200).mean(), "#FFFFFF"),
    }
    for m in (mas_to_show or []):
        if m in ma_defs:
            ser, clr = ma_defs[m]
            aligned = ser.reindex(df_p.index)
            if aligned.notna().sum() > 2:
                add_plots.append(mpf.make_addplot(aligned, color=clr, width=1.2))
    mc = mpf.make_marketcolors(up="#089981", down="#F23645", edge="inherit", wick="inherit", volume="in")
    s = mpf.make_mpf_style(base_mpf_style="nightclouds", marketcolors=mc, facecolor="#131722", figcolor="#131722", gridcolor="#2a2e39")
    buf = io.BytesIO()
    kwargs = dict(
        type="candle", style=s, title=f"[S{screener_num}·{side_tag}] {clean_name} · {tf_label} (Last: {last_p}) · MYT",
        ylabel="", figsize=(9, 4.5), tight_layout=True, savefig=dict(fname=buf, dpi=150, facecolor="#131722")
    )
    if add_plots:
        kwargs["addplot"] = add_plots
    mpf.plot(df_p, **kwargs)
    plt.close("all")
    buf.seek(0)
    return buf.getvalue()


def _push_scan_discord_bg(req_dict, long_res, short_res, slot_str):
    wh = (req_dict.get("webhook_url") or "").strip()
    push_mode = req_dict.get("push_mode") or ""
    if not wh or push_mode not in ("5m", "30m"):
        return
    prev_long = set(req_dict.get("prev_sent_long") or [])
    prev_short = set(req_dict.get("prev_sent_short") or [])
    to_send_long = long_res if push_mode == "30m" else [x for x in long_res if x["Ticker"] not in prev_long]
    to_send_short = short_res if push_mode == "30m" else [x for x in short_res if x["Ticker"] not in prev_short]
    mode_lbl = "30-Min All Matches" if push_mode == "30m" else "5-Min New Matches Only"
    screener_num = req_dict.get("screener_num", 1)
    chart_tf = req_dict.get("chart_tf", "15m")
    csm_tf = req_dict.get("csm_tf", "H1")
    mas = req_dict.get("mas") or ["EMA 6", "EMA 18", "EMA 20", "EMA 50", "SMA 200"]

    try:
        csm_d = compute_csm()
        csm_png = build_csm_discord_snapshot(csm_d, csm_tf)
    except Exception:
        csm_png = None

    for side_lbl, items in [("LONG", to_send_long), ("SHORT", to_send_short)]:
        if not items:
            continue
        lines = [f"• **{x['Ticker']}** | Price: `{x['Last Price']}`" for x in items[:15]]
        try:
            requests.post(
                wh,
                json={"content": f"🚨 **[Screener-{screener_num} · {side_lbl}] {mode_lbl} ({slot_str} MYT) · Chart: `{chart_tf}`:**\n" + "\n".join(lines)},
                timeout=20,
            )
            time.sleep(0.4)
            if csm_png:
                requests.post(
                    wh,
                    data={"payload_json": json.dumps({"content": f"📊 **Currency Strength Meter ({csm_tf}) · S{screener_num}·{side_lbl} · {slot_str} MYT**"})},
                    files={"file": ("csm_meter.png", csm_png, "image/png")},
                    timeout=30,
                )
                time.sleep(0.5)
            raw_chart, n4h_chart = fetch_tf_data([x["Ticker"] for x in items[:15]], chart_tf)
            for item in items[:15]:
                sym = item["Ticker"]
                df_chart = extract_sym_df(raw_chart, sym, n4h_chart)
                if not df_chart.empty:
                    lp = round(float(df_chart["Close"].iloc[-1]), 5)
                    png_chart = render_mpf_candle_png(sym, df_chart, chart_tf, lp, mas, side_lbl, screener_num)
                    requests.post(
                        wh,
                        data={"payload_json": json.dumps({"content": f"🎯 **[S{screener_num}·{side_lbl}] {sym.replace('=X', '')}** | Last: `{lp}` · `{chart_tf}` · {slot_str} MYT"})},
                        files={"file": (f"{sym.replace('=X', '')}_{chart_tf}.png", png_chart, "image/png")},
                        timeout=30,
                    )
                    time.sleep(0.5)
        except Exception as e:
            print(f"[Discord BG Error] {e}")


def _eco_alert_loop():
    while True:
        try:
            cfg = _ECO_ALERT_CFG
            if cfg.get("enabled") and cfg.get("webhook_url"):
                cached = get_cache("eco_cal", 3600)
                events = (cached or {}).get("events", [])
                now_ms = int(now_myt().timestamp() * 1000)
                allowed_impacts = set(cfg.get("impacts") or [])
                for ev in events:
                    if ev.get("impact") not in allowed_impacts:
                        continue
                    diff_min = (ev["ts_ms"] - now_ms) / 60000.0
                    for win in (30, 15, 5):
                        if (win - 1.2) <= diff_min <= (win + 0.3):
                            key = f"{ev['ts_ms']}_{ev['country']}_{ev['title']}_{win}"
                            if key not in _SENT_ECO_ALERTS:
                                _SENT_ECO_ALERTS.add(key)
                                msg = (
                                    f"⏰ **Economic Alert ({win}m left)** {ev['flag']} **{ev['country']}** | "
                                    f"[{ev['impact']}] **{ev['title']}** @ `{ev['time_12h']} MYT` "
                                    f"(Fcst: `{ev['forecast']}`, Prev: `{ev['previous']}`)"
                                )
                                requests.post(cfg["webhook_url"], json={"content": msg}, timeout=15)
        except Exception as e:
            print(f"[Eco Alert Loop Error] {e}")
        time.sleep(60)


threading.Thread(target=_eco_alert_loop, daemon=True).start()


class ScanRequest(BaseModel):
    screener_num: int
    long_rules: List[Dict[str, Any]]
    short_rules: List[Dict[str, Any]]
    run_long: bool = True
    run_short: bool = True
    custom_tickers: str = ""
    chart_tf: str = "15m"
    mas: List[str] = ["EMA 6", "EMA 18", "EMA 20", "EMA 50", "SMA 200"]
    webhook_url: str = ""
    push_mode: str = ""
    prev_sent_long: List[str] = []
    prev_sent_short: List[str] = []
    csm_tf: str = "H1"


@app.get("/health")
async def health():
    return {"ok": True, "time_myt": now_myt().isoformat()}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "default_long_1": json.dumps(DEFAULT_LONG_RULES_1),
            "default_short_1": json.dumps(DEFAULT_SHORT_RULES_1),
            "default_long_2": json.dumps(DEFAULT_LONG_RULES_2),
            "default_short_2": json.dumps(DEFAULT_SHORT_RULES_2),
            "forex_list": json.dumps(FOREX_LIST),
        },
    )


@app.get("/api/csm")
async def api_csm(force: bool = False):
    if force:
        with _CACHE_LOCK:
            _CACHE.pop("csm_data", None)
    return JSONResponse(compute_csm())


@app.get("/api/pair-rate")
async def api_pair_rate(pair: str):
    pair = pair.upper().strip()
    cache_k = f"rate_{pair}"
    cached = get_cache(cache_k, 45)
    if cached:
        return JSONResponse(cached)

    ticker = f"{pair}=X"
    live_price = None
    try:
        df = yf.download(ticker, period="5d", interval="15m", progress=False)
        if df is not None and not df.empty:
            c = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
            c = c.dropna()
            if not c.empty:
                live_price = float(c.iloc[-1])
    except Exception:
        pass

    quote = pair[3:6]
    q_to_usd = 1.0
    if quote != "USD":
        if pair.startswith("USD") and live_price and live_price > 0:
            q_to_usd = 1.0 / live_price
        else:
            for tk, inv in [(f"{quote}USD=X", False), (f"USD{quote}=X", True)]:
                try:
                    d = yf.download(tk, period="5d", interval="1h", progress=False)
                    if d is not None and not d.empty and "Close" in d.columns:
                        c2 = d["Close"].iloc[:, 0] if isinstance(d["Close"], pd.DataFrame) else d["Close"]
                        v = float(c2.dropna().iloc[-1])
                        if v > 0:
                            q_to_usd = (1.0 / v) if inv else v
                            break
                except Exception:
                    pass

    out = {"pair": pair, "price": live_price, "q_to_usd": q_to_usd}
    set_cache(cache_k, out)
    return JSONResponse(out)


@app.get("/api/chart")
async def api_chart(ticker: str, tf: str = "15m"):
    cache_k = f"chart_{ticker}_{tf}"
    cached = get_cache(cache_k, 45)
    if cached:
        return JSONResponse(cached)

    raw, n4h = fetch_tf_data([ticker], tf)
    df_c = extract_sym_df(raw, ticker, n4h)
    if df_c.empty:
        return JSONResponse({"error": "No data"}, status_code=404)

    df_tail = df_c.tail(90)
    out = {
        "ticker": ticker,
        "tf": tf,
        "last_price": round(float(df_tail["Close"].iloc[-1]), 5),
        "timestamps": [ts.strftime("%m-%d %H:%M") for ts in df_tail.index],
        "open": df_tail["Open"].round(5).tolist(),
        "high": df_tail["High"].round(5).tolist(),
        "low": df_tail["Low"].round(5).tolist(),
        "close": df_tail["Close"].round(5).tolist(),
        "ema6": df_c["Close"].ewm(span=6, adjust=False).mean().reindex(df_tail.index).round(5).tolist(),
        "ema18": df_c["Close"].ewm(span=18, adjust=False).mean().reindex(df_tail.index).round(5).tolist(),
        "ema20": df_c["Close"].ewm(span=20, adjust=False).mean().reindex(df_tail.index).round(5).tolist(),
        "ema50": df_c["Close"].ewm(span=50, adjust=False).mean().reindex(df_tail.index).round(5).tolist(),
        "sma200": df_c["Close"].rolling(200).mean().reindex(df_tail.index).bfill().round(5).tolist(),
    }
    set_cache(cache_k, out)
    return JSONResponse(out)


@app.post("/api/scan")
async def api_scan(req: ScanRequest):
    target_list = FOREX_LIST[:]
    if req.custom_tickers.strip():
        target_list.extend([x.strip().upper() for x in req.custom_tickers.split(",") if x.strip()])
    target_list = [t for t in dict.fromkeys(target_list) if "MYR" not in t.upper()]

    all_tfs = []
    if req.run_long:
        all_tfs.extend([r["tf"] for r in req.long_rules])
    if req.run_short:
        all_tfs.extend([r["tf"] for r in req.short_rules])
    req_tfs = list(dict.fromkeys(all_tfs))

    tf_cache = {tf: fetch_tf_data(target_list, tf) for tf in req_tfs}

    def eval_rules(rules_list):
        if not rules_list:
            return []
        matched = []
        for sym in target_list:
            ok_all, info = True, {"Ticker": sym}
            for rule in rules_list:
                raw_d, n4h = tf_cache[rule["tf"]]
                dfs = extract_sym_df(raw_d, sym, n4h)
                if dfs.empty:
                    ok_all = False
                    break
                if "Last Price" not in info:
                    info["Last Price"] = round(float(dfs["Close"].iloc[-1]), 5)
                if not check_rule(dfs, rule):
                    ok_all = False
                    break
            if ok_all:
                matched.append(info)
        return matched

    long_res = eval_rules(req.long_rules) if req.run_long else []
    short_res = eval_rules(req.short_rules) if req.run_short else []

    slot_str = now_myt().strftime("%Y-%m-%d %H:%M")
    if req.webhook_url.strip() and req.push_mode in ("5m", "30m"):
        threading.Thread(
            target=_push_scan_discord_bg,
            args=(req.model_dump(), long_res, short_res, slot_str),
            daemon=True,
        ).start()

    return JSONResponse({
        "LONG": long_res,
        "SHORT": short_res,
        "scanned_at": now_myt().strftime("%H:%M:%S MYT"),
    })


@app.get("/api/calendar")
async def api_calendar(force: bool = False):
    if not force:
        cached = get_cache("eco_cal", 600)
        if cached and cached.get("events"):
            return JSONResponse(cached)

    urls = [
        "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
        "https://cdn-nfs.faireconomy.media/ff_calendar_thisweek.json",
    ]
    last_err = ""
    for url in urls:
        try:
            r = requests.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "application/json,text/plain,*/*",
                },
                timeout=15,
            )
            r.raise_for_status()
            raw_list = r.json()
            if not isinstance(raw_list, list):
                continue

            events = []
            for item in raw_list:
                dt_str = item.get("date", "")
                try:
                    dt_obj = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).astimezone(MYT_TZ)
                except Exception:
                    continue
                ccy = (item.get("country") or "ALL").upper()
                events.append({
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
                })

            if events:
                events.sort(key=lambda x: x["ts_ms"])
                res = {"events": events, "source": url}
                set_cache("eco_cal", res)
                return JSONResponse(res)
        except Exception as e:
            last_err = f"{url}: {e}"

    old = _CACHE.get("eco_cal")
    if old and old.get("val", {}).get("events"):
        return JSONResponse(old["val"])
    return JSONResponse({"events": [], "error": last_err or "Calendar feed unavailable"}, status_code=200)


class EcoAlertConfigReq(BaseModel):
    enabled: bool
    webhook_url: str = ""
    impacts: List[str] = ["Holiday", "Low", "Medium", "High"]


@app.post("/api/calendar/alerts-config")
async def api_calendar_alerts_config(req: EcoAlertConfigReq):
    _ECO_ALERT_CFG["enabled"] = req.enabled
    if req.webhook_url.strip():
        _ECO_ALERT_CFG["webhook_url"] = req.webhook_url.strip()
    _ECO_ALERT_CFG["impacts"] = req.impacts
    return JSONResponse({"ok": True, "config": {**_ECO_ALERT_CFG, "webhook_url": bool(_ECO_ALERT_CFG["webhook_url"])}})


class EcoDiscordReq(BaseModel):
    webhook_url: str
    content: str


@app.post("/api/eco-discord")
async def api_eco_discord(req: EcoDiscordReq):
    if req.webhook_url.strip():
        requests.post(req.webhook_url.strip(), json={"content": req.content}, timeout=15)
    return JSONResponse({"ok": True})
