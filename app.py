import io
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False

st.set_page_config(
    page_title="My NSE Pro Scanner",
    page_icon="📈",
    layout="wide",
)

IST = timezone(timedelta(hours=5, minutes=30))

NSE_HDR = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

RSS_HDR = {
    "User-Agent": NSE_HDR["User-Agent"],
}

# Fallback regex: Liquid / ETF / Gold-Silver funds blocker
ETF_SYM_RE = re.compile(
    r"(ETF$|IETF$|BEES$|GOLDCASE$|SILVERCASE$|LIQUIDCASE$|"
    r"^LIQUID|^CASHIETF|^SETF|^GILT|^EBBETF|^LTGILT|^MOGSEC|"
    r"^SDL|^BHARAT22|^CPSEETF|^ICICIB22|^NETF|^MAFANG|"
    r"^GOLD\d|^SILVER\d|^MON100$|^MAHKTECH$|^HNGSNGBEES$)",
    re.IGNORECASE,
)
ETF_NAME_RE = re.compile(
    r"(\bETF\b|\bETFS\b|EXCHANGE TRADED|MUTUAL FUND|"
    r"INDEX FUND|LIQUID FUND|\bREIT\b|\bINVIT\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------
# HELPERS: LINKS, COLORS & CLEAN NUMBER FORMATTING
# ---------------------------------------------------
def tv_link(symbol):
    s = str(symbol).strip().upper()
    s = s.replace(".NS", "").replace("&", "_").replace("-", "_")
    return f"https://in.tradingview.com/chart/?symbol=NSE:{urllib.parse.quote(s)}"


def color_badge(val):
    s = str(val)
    if any(k in s for k in [
        "🟡", "Warning", "Average", "Sideways", "Mixed", "Doji", "Inside Bar"
    ]):
        return (
            "background-color: rgba(255, 193, 7, 0.20);"
            "color: #ffd54f; font-weight: bold;"
        )
    if any(k in s for k in [
        "🟢", "Bullish", "Strong", "Pre-Breakout", "Fresh Breakout",
        "Fresh + Add-On", "Support", "Hammer", "Morning Star",
        "White Soldiers", "Piercing", "VCP", "Cup",
        "Double Bottom", "Ascending"
    ]):
        return (
            "background-color: rgba(0, 200, 83, 0.22);"
            "color: #00e676; font-weight: bold;"
        )
    if any(k in s for k in [
        "🔴", "Bearish", "Weak", "Shooting Star", "Hanging Man",
        "Evening Star", "Black Crows", "Dark Cloud", "Double Top",
        "Descending", "Downtrend", "Breakdown", "Exit", "Fresh Short"
    ]):
        return (
            "background-color: rgba(255, 23, 68, 0.22);"
            "color: #ff5252; font-weight: bold;"
        )
    return ""


def color_signed(val):
    try:
        v = float(val)
        if v > 0:
            return (
                "background-color: rgba(0, 200, 83, 0.16);"
                "color: #00e676; font-weight: bold;"
            )
        if v < 0:
            return (
                "background-color: rgba(255, 23, 68, 0.16);"
                "color: #ff5252; font-weight: bold;"
            )
    except Exception:
        pass
    return ""


def color_rsi(val):
    try:
        v = float(val)
        if v >= 85 or v <= 15:
            return (
                "background-color: rgba(255, 193, 7, 0.22);"
                "color: #ffd54f; font-weight: bold;"
            )
        if v > 50:
            return (
                "background-color: rgba(0, 200, 83, 0.16);"
                "color: #00e676; font-weight: bold;"
            )
        return (
            "background-color: rgba(59, 130, 246, 0.20);"
            "color: #60a5fa; font-weight: bold;"
        )
    except Exception:
        pass
    return ""


NUM_FMT = {
    "Price (₹)": "{:,.2f}",
    "LTP (₹)": "{:,.2f}",
    "CLOSE_PRICE": "{:,.2f}",
    "Chg %": "{:+.2f}",
    "CHG_%": "{:+.2f}",
    "Avg Chg %": "{:+.2f}",
    "Deliv %": "{:.1f}",
    "DELIV_PER": "{:.1f}",
    "Avg Deliv %": "{:.1f}",
    "Breadth %": "{:.1f}",
    "Turn (₹ Cr)": "{:,.1f}",
    "TURNOVER_CR": "{:,.1f}",
    "Turnover (₹ Cr)": "{:,.0f}",
    "TTL_TRD_QNTY": "{:,.0f}",
    "MCap (₹ Cr)": "{:,.0f}",
    "ROE %": "{:.1f}",
    "D/E": "{:.2f}",
    "PE": "{:.1f}",
    "Sales Gr %": "{:.1f}",
    "RSI(9)": "{:.1f}",
    "RSI(14)": "{:.1f}",
    "EMA(3)": "{:.1f}",
    "WMA(21)": "{:.1f}",
    "20 SMA (₹)": "{:,.2f}",
    "BB W%": "{:.2f}",
    "Vol x": "{:.2f}",
    "Mom Score": "{:.0f}",
    "SL (₹)": "{:,.2f}",
    "SL (20 SMA)": "{:,.2f}",
    "1:2 Target (₹)": "{:,.2f}",
    "BB Upper (₹)": "{:,.2f}",
    "BB Lower (₹)": "{:,.2f}",
    "Prev High (₹)": "{:,.2f}",
    "Prev Low (₹)": "{:,.2f}",
    "Upside %": "{:+.2f}",
    "Down %": "{:+.2f}",
    "Spread": "{:.1f}",
    "Qty": "{:,.0f}",
}


def make_styled(df_in, badges=None, signed=None, rsis=None):
    styler = df_in.style
    if badges:
        cols = [c for c in badges if c in df_in.columns]
        if cols:
            styler = styler.map(color_badge, subset=cols)
    if signed:
        cols = [c for c in signed if c in df_in.columns]
        if cols:
            styler = styler.map(color_signed, subset=cols)
    if rsis:
        cols = [c for c in rsis if c in df_in.columns]
        if cols:
            styler = styler.map(color_rsi, subset=cols)
    fmt = {k: v for k, v in NUM_FMT.items() if k in df_in.columns}
    if fmt:
        styler = styler.format(fmt, na_rep="—")
    return styler


# ---------------------------------------------------
# 1. NSE EQUITY LIST, ETF LIST, NIFTY 500 & BHAVCOPY
# ---------------------------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_eq_and_etf_sets():
    eq_set, etf_set = set(), set()
    try:
        url_eq = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
        r = requests.get(url_eq, headers=NSE_HDR, timeout=12)
        if r.status_code == 200 and "SYMBOL" in r.text.upper():
            edf = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
            edf.columns = [c.strip().upper() for c in edf.columns]
            if "SERIES" in edf.columns:
                edf["SERIES"] = edf["SERIES"].astype(str).str.strip().str.upper()
                edf = edf[edf["SERIES"] == "EQ"]
            if "NAME OF COMPANY" in edf.columns:
                bad = edf["NAME OF COMPANY"].astype(str).apply(
                    lambda x: bool(ETF_NAME_RE.search(x))
                )
                edf = edf[~bad]
            if "SYMBOL" in edf.columns:
                eq_set = set(edf["SYMBOL"].dropna().astype(str).str.strip().str.upper())
    except Exception:
        pass

    try:
        url_etf = "https://nsearchives.nseindia.com/content/equities/eq_etfseclist.csv"
        r2 = requests.get(url_etf, headers=NSE_HDR, timeout=12)
        if r2.status_code == 200 and "SYMBOL" in r2.text.upper():
            tdf = pd.read_csv(io.StringIO(r2.text), on_bad_lines="skip")
            tdf.columns = [c.strip().upper() for c in tdf.columns]
            if "SYMBOL" in tdf.columns:
                etf_set = set(tdf["SYMBOL"].dropna().astype(str).str.strip().str.upper())
    except Exception:
        pass

    return eq_set, etf_set


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nifty_list(csv_name="ind_nifty500list.csv"):
    urls = [
        f"https://nsearchives.nseindia.com/content/indices/{csv_name}",
        f"https://www.niftyindices.com/IndexConstituent/{csv_name}",
    ]
    for url in urls:
        try:
            r = requests.get(url, headers=NSE_HDR, timeout=12)
            if r.status_code != 200 or "SYMBOL" not in r.text.upper():
                continue
            idf = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
            idf.columns = [c.strip() for c in idf.columns]
            if "Symbol" not in idf.columns:
                continue
            idf["Symbol"] = idf["Symbol"].dropna().astype(str).str.strip().str.upper()
            if "Industry" in idf.columns:
                idf["Industry"] = idf["Industry"].fillna("Other").astype(str).str.strip()
            else:
                idf["Industry"] = "Other"
            keep = (
                (idf["Symbol"] != "")
                & (idf["Symbol"] != "DUMMY")
                & (~idf["Symbol"].apply(lambda s: bool(ETF_SYM_RE.search(s))))
            )
            idf = idf[keep].drop_duplicates(subset=["Symbol"])
            if len(idf) >= 25:
                return idf["Symbol"].tolist(), dict(zip(idf["Symbol"], idf["Industry"]))
        except Exception:
            continue
    return [], {}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_bhavcopy():
    eq_set, etf_set = fetch_eq_and_etf_sets()
    today = datetime.now(IST)
    base_url = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_"
    for i in range(8):
        dt = today - timedelta(days=i)
        url = f"{base_url}{dt.strftime('%d%m%Y')}.csv"
        try:
            res = requests.get(url, headers=NSE_HDR, timeout=12)
            if res.status_code != 200 or "SYMBOL" not in res.text:
                continue
            raw = pd.read_csv(io.StringIO(res.text), on_bad_lines="skip")
            raw.columns = raw.columns.str.strip()
            raw["SYMBOL"] = raw["SYMBOL"].astype(str).str.strip().str.upper()
            raw["SERIES"] = raw["SERIES"].astype(str).str.strip().str.upper()
            raw = raw[raw["SERIES"] == "EQ"].drop_duplicates(subset=["SYMBOL"]).copy()

            num_cols = [
                "PREV_CLOSE", "CLOSE_PRICE", "TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER"
            ]
            for col in num_cols:
                raw[col] = pd.to_numeric(raw[col], errors="coerce")
            raw = raw.dropna(subset=["PREV_CLOSE", "CLOSE_PRICE", "DELIV_PER"])
            raw = raw[raw["PREV_CLOSE"] > 0].copy()
            raw["TTL_TRD_QNTY"] = raw["TTL_TRD_QNTY"].fillna(0)

            def is_bad(sym):
                if sym in etf_set or ETF_SYM_RE.search(sym):
                    return True
                if eq_set and (sym not in eq_set):
                    return True
                return False

            total_n = len(raw)
            clean = raw[~raw["SYMBOL"].apply(is_bad)].copy()
            removed = total_n - len(clean)

            clean["CHG_%"] = (
                (clean["CLOSE_PRICE"] - clean["PREV_CLOSE"]) / clean["PREV_CLOSE"] * 100
            ).round(2)
            clean["TURNOVER_CR"] = (
                (clean["CLOSE_PRICE"] * clean["TTL_TRD_QNTY"]) / 1e7
            ).round(2)
            clean["Chart"] = clean["SYMBOL"].apply(tv_link)
            return clean, dt.strftime("%d-%b-%Y"), removed, (len(eq_set) > 500)
        except Exception:
            continue
    return None, None, 0, False


# ---------------------------------------------------
# 2. FAST INDICATORS (RSI, WMA, EMA, BOLLINGER)
# ---------------------------------------------------
def calc_rsi(close, length=9):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_g = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_l = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_l == 0) & (avg_g > 0), 100.0)
    rsi = rsi.mask((avg_l == 0) & (avg_g == 0), 50.0)
    return rsi


def calc_wma_fast(series, length=21):
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) >= length:
        w = np.arange(1, length + 1, dtype=float)
        w = w / w.sum()
        win = np.lib.stride_tricks.sliding_window_view(arr, length)
        out[length - 1 :] = win @ w
    return pd.Series(out, index=series.index)


def add_indicators(hist_df):
    out = hist_df.copy()
    close = out["Close"].squeeze()
    vol = out["Volume"].squeeze()

    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()
    out["RSI14"] = calc_rsi(close, 14)

    out["hm_rsi"] = calc_rsi(close, 9)
    out["hm_ema3"] = out["hm_rsi"].ewm(span=3, adjust=False).mean()
    out["hm_wma21"] = calc_wma_fast(out["hm_rsi"], 21)

    out["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    out["bb_upper"] = out["bb_mid"] + 2.0 * bb_std
    out["bb_lower"] = out["bb_mid"] - 2.0 * bb_std
    out["bb_w"] = ((out["bb_upper"] - out["bb_lower"]) / out["bb_mid"]) * 100.0
    out["bb_q25"] = out["bb_w"].rolling(50).quantile(0.25)

    vol_avg = vol.rolling(20).mean().shift(1)
    out["vol_ratio"] = vol / vol_avg.replace(0.0, np.nan)
    return out


# ---------------------------------------------------
# 3. CANDLESTICK & CHART PATTERNS
# ---------------------------------------------------
def detect_candle(hist):
    if len(hist) < 8:
        return "—"
    c, p1, p2 = hist.iloc[-1], hist.iloc[-2], hist.iloc[-3]
    co, ch, cl, cc = float(c["Open"]), float(c["High"]), float(c["Low"]), float(c["Close"])
    p1o, p1h, p1l, p1c = float(p1["Open"]), float(p1["High"]), float(p1["Low"]), float(p1["Close"])
    p2o, p2c = float(p2["Open"]), float(p2["Close"])

    rng = ch - cl
    if rng <= 0:
        return "—"
    body = abs(cc - co)
    up = ch - max(cc, co)
    lo = min(cc, co) - cl
    p1b = abs(p1c - p1o)
    p2b = abs(p2c - p2o)

    sma5 = float(hist["Close"].iloc[-6:-1].mean())
    down_tr = p1c < sma5
    up_tr = p1c > sma5

    if (p2c < p2o and p2b > 0 and p1b <= 0.45 * p2b
            and cc > co and cc >= (p2o + p2c) / 2.0 and down_tr):
        return "🟢 Morning Star"
    if (p2c > p2o and p2b > 0 and p1b <= 0.45 * p2b
            and cc < co and cc <= (p2o + p2c) / 2.0 and up_tr):
        return "🔴 Evening Star"
    if (p2c > p2o and p1c > p1o and cc > co
            and cc > p1c > p2c and co >= p1o >= p2o):
        return "🟢 3 White Soldiers"
    if (p2c < p2o and p1c < p1o and cc < co
            and cc < p1c < p2c and co <= p1o <= p2o):
        return "🔴 3 Black Crows"
    if (p1c < p1o and cc > co and co <= p1c and cc >= p1o and body > p1b):
        return "🟢 Bullish Engulfing"
    if (p1c > p1o and cc < co and co >= p1c and cc <= p1o and body > p1b):
        return "🔴 Bearish Engulfing"
    if (p1c < p1o and cc > co and co < p1c
            and (p1o + p1c) / 2.0 < cc < p1o):
        return "🟢 Piercing Line"
    if (p1c > p1o and cc < co and co > p1c
            and p1o < cc < (p1o + p1c) / 2.0):
        return "🔴 Dark Cloud Cover"
    if body >= 0.85 * rng:
        return "🟢 Bullish Marubozu" if cc > co else "🔴 Bearish Marubozu"
    if body <= 0.12 * rng:
        if lo >= 2.2 * max(up, rng * 0.05) and up <= 0.25 * rng:
            return "🟢 Dragonfly Doji"
        if up >= 2.2 * max(lo, rng * 0.05) and lo <= 0.25 * rng:
            return "🔴 Gravestone Doji"
        return "🟡 Doji"
    if lo >= 2.0 * body and up <= 0.4 * body:
        return "🟢 Hammer" if down_tr else "🔴 Hanging Man"
    if up >= 2.0 * body and lo <= 0.4 * body:
        return "🔴 Shooting Star" if up_tr else "🟢 Inverted Hammer"
    if ch <= p1h and cl >= p1l:
        return "🟡 Inside Bar"
    return "—"


def detect_chart_pat(hist):
    if len(hist) < 60:
        return "—"
    closes = hist["Close"].to_numpy(dtype=float)
    highs = hist["High"].to_numpy(dtype=float)
    lows = hist["Low"].to_numpy(dtype=float)

    r1 = (highs[-30:-20].max() - lows[-30:-20].min()) / max(closes[-21], 1e-6)
    r2 = (highs[-20:-10].max() - lows[-20:-10].min()) / max(closes[-11], 1e-6)
    r3 = (highs[-10:].max() - lows[-10:].min()) / max(closes[-1], 1e-6)
    if r1 > r2 > r3 and r3 <= 0.08 and closes[-1] >= highs[-30:].max() * 0.94:
        return "🟢 VCP (Bullish)"

    lh = highs[-60:-40].max()
    clow = lows[-40:-15].min()
    rh = highs[-15:-5].max()
    hlow = lows[-5:].min()
    depth = (lh - clow) / max(lh, 1e-6)
    if (0.12 <= depth <= 0.35 and abs(lh - rh) / max(lh, 1e-6) <= 0.06
            and hlow > clow and closes[-1] >= rh * 0.95):
        return "🟢 Cup & Handle"

    l1, l2 = lows[-50:-25].min(), lows[-25:-5].min()
    mh = highs[-35:-10].max()
    if (abs(l1 - l2) / max(l1, 1e-6) <= 0.035
            and (mh - l1) / max(l1, 1e-6) >= 0.08
            and closes[-1] >= mh * 0.96):
        return "🟢 Double Bottom"

    res_h = highs[-30:].max()
    hits = np.sum(highs[-30:] >= res_h * 0.985)
    lf, ls = lows[-30:-15].min(), lows[-15:].min()
    if hits >= 2 and ls > lf * 1.03 and closes[-1] >= res_h * 0.95:
        return "🟢 Ascending Triangle"

    h1, h2 = highs[-50:-25].max(), highs[-25:-5].max()
    ml = lows[-35:-10].min()
    if (abs(h1 - h2) / max(h1, 1e-6) <= 0.035
            and (h1 - ml) / max(h1, 1e-6) >= 0.08
            and closes[-1] <= ml * 1.04):
        return "🔴 Double Top"

    sup_l = lows[-30:].min()
    shits = np.sum(lows[-30:] <= sup_l * 1.015)
    hf, hs = highs[-30:-15].max(), highs[-15:].max()
    if shits >= 2 and hs < hf * 0.97 and closes[-1] <= sup_l * 1.05:
        return "🔴 Descending Triangle"

    return "—"


# ---------------------------------------------------
# 4. SHARED BATCHED YFINANCE DOWNLOADER
# ---------------------------------------------------
def extract_ohlcv(raw, ticker):
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)
        if ticker in lvl0:
            sub = raw[ticker].copy()
        elif ticker in lvl1:
            sub = raw.xs(ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    else:
        sub = raw.copy()

    sub.columns = [str(c).strip().capitalize() for c in sub.columns]
    req = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in sub.columns for col in req):
        return pd.DataFrame()
    sub = sub[req].apply(pd.to_numeric, errors="coerce")
    sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
    sub = sub[~sub.index.duplicated(keep="last")].sort_index()
    return sub


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_yf_batch(batch_tuple, period, interval):
    out = {}
    tickers = [f"{s}.NS" if not s.endswith((".NS", ".BO")) else s for s in batch_tuple]
    try:
        raw = yf.download(
            tickers=tickers,
            period=period,
            interval=interval,
            group_by="ticker",
            auto_adjust=False,
            threads=True,
            progress=False,
        )
        min_bars = 40 if interval == "1wk" else 65
        for t in tickers:
            t_df = extract_ohlcv(raw, t)
            if not t_df.empty and len(t_df) >= min_bars:
                out[t.replace(".NS", "")] = t_df
    except Exception:
        pass
    return out


def download_universe(symbols, period="1y", interval="1d", batch_size=50, label="NSE"):
    data_map = {}
    uniq = list(dict.fromkeys([s.strip().upper() for s in symbols if s and str(s).strip()]))
    if not uniq:
        return data_map
    n_batch = int(np.ceil(len(uniq) / batch_size))
    prog = st.progress(0.0, text=f"{label} ({len(uniq)} stocks) load ho raha hai...")
    for i in range(n_batch):
        batch = tuple(uniq[i * batch_size : (i + 1) * batch_size])
        data_map.update(fetch_yf_batch(batch, period, interval))
        prog.progress((i + 1) / n_batch, text=f"{label}: Batch {i + 1}/{n_batch}...")
        if n_batch > 3 and i < n_batch - 1:
            time.sleep(0.15)
    prog.empty()
    return data_map


# ---------------------------------------------------
# 5. SNAPSHOT ENGINE & SECTOR BOARD
# ---------------------------------------------------
def build_snapshot(data_map, bhav_map, sec_map):
    rows = []
    for sym, raw_df in data_map.items():
        try:
            d = add_indicators(raw_df)
            req = ["EMA20", "EMA50", "hm_rsi", "hm_ema3", "hm_wma21", "bb_mid"]
            if len(d) < 60 or d[req].iloc[-2:].isna().any().any():
                continue
            c, p = d.iloc[-1], d.iloc[-2]
            close, p_close = float(c["Close"]), float(p["Close"])
            if close <= 0 or p_close <= 0:
                continue

            b = bhav_map.get(sym, {})
            chg = float(b.get("CHG_%", (close - p_close) / p_close * 100.0))
            deliv = float(b["DELIV_PER"]) if b.get("DELIV_PER") is not None else np.nan
            turn = float(b["TURNOVER_CR"]) if b.get("TURNOVER_CR") is not None else np.nan

            e20, e50 = float(c["EMA20"]), float(c["EMA50"])
            pe20, pe50 = float(p["EMA20"]), float(p["EMA50"])
            rsi9, ema3, wma21 = float(c["hm_rsi"]), float(c["hm_ema3"]), float(c["hm_wma21"])
            rsi14 = float(c["RSI14"]) if pd.notna(c["RSI14"]) else np.nan
            bb_mid = float(c["bb_mid"])
            vx = float(c["vol_ratio"]) if pd.notna(c["vol_ratio"]) else 1.0

            if pe20 <= pe50 and e20 > e50:
                ema_st = "🟢 Bullish Cross (20>50)"
            elif pe20 >= pe50 and e20 < e50:
                ema_st = "🔴 Bearish Cross (20<50)"
            elif close > e20 > e50:
                ema_st = "🟢 Bullish (Above 20/50)"
            elif close < e20 < e50:
                ema_st = "🔴 Bearish (Below 20/50)"
            else:
                ema_st = "🟡 Sideways"

            if rsi9 >= 85 and wma21 > rsi9:
                hm_st = "🟡 Top Warning"
            elif rsi9 <= 15 and wma21 < rsi9:
                hm_st = "🟡 Bottom Warning"
            elif rsi9 > 50 and ema3 > 50 and wma21 > 50 and rsi9 > ema3 > wma21:
                hm_st = "🟢 Strong Momentum"
            elif rsi9 > 50 and ema3 > 50 and close > bb_mid:
                hm_st = "🟢 HM Bullish"
            elif rsi9 < 50 and ema3 < 50 and wma21 < 50 and rsi9 < ema3 < wma21:
                hm_st = "🔴 Strong Bearish"
            elif rsi9 < 50 and ema3 < 50 and close < bb_mid:
                hm_st = "🔴 HM Bearish"
            else:
                hm_st = "🟡 Sideways/Wait"

            hi20 = float(d["High"].iloc[-21:-1].max())
            lo20 = float(d["Low"].iloc[-21:-1].min())
            dist_hi = ((hi20 - close) / max(hi20, 1e-6)) * 100.0
            rng5 = ((d["High"].iloc[-5:].max() - d["Low"].iloc[-5:].min()) / close) * 100.0

            if close > hi20 and vx >= 1.5:
                setup = "🟢 Fresh Breakout + Vol"
            elif close > e20 > e50 and 0 <= dist_hi <= 4.5 and rng5 <= 7.5:
                setup = "🟢 Pre-Breakout Entry"
            elif close > e50 and abs(close - e20) / max(e20, 1e-6) <= 0.018:
                setup = "🟢 20 EMA Support"
            elif close < lo20:
                setup = "🔴 Breakdown (Bearish)"
            else:
                setup = "—"

            score = 0
            if close > e20 > e50:
                score += 25
            elif close > e20:
                score += 10
            if rsi9 > 50 and ema3 > 50:
                score += 15
            if wma21 > 50 and rsi9 > ema3 > wma21:
                score += 15
            if chg > 0:
                score += min(15, int(round(chg * 3.5 + 2)))
            if vx >= 1.5:
                score += 15
            elif vx >= 1.2:
                score += 8
            if pd.notna(deliv):
                score += 10 if deliv >= 50 else (5 if deliv >= 40 else 0)
            if dist_hi <= 3.0 and chg > 0:
                score += 5

            rows.append({
                "SYMBOL": sym,
                "Sector": sec_map.get(sym, "Other"),
                "Price (₹)": round(close, 2),
                "Chg %": round(chg, 2),
                "Deliv %": round(deliv, 1) if pd.notna(deliv) else np.nan,
                "Turn (₹ Cr)": round(turn, 1) if pd.notna(turn) else np.nan,
                "Mom Score": min(100, score),
                "EMA 20/50": ema_st,
                "HM Signal": hm_st,
                "Entry Setup": setup,
                "Chart Pattern": detect_chart_pat(d),
                "Candle Pattern": detect_candle(d),
                "Vol x": round(vx, 2),
                "RSI(9)": round(rsi9, 1),
                "RSI(14)": round(rsi14, 1) if pd.notna(rsi14) else np.nan,
                "Chart": tv_link(sym),
            })
        except Exception:
            continue

    sdf = pd.DataFrame(rows)
    if not sdf.empty:
        sdf = sdf.sort_values(["Mom Score", "Chg %"], ascending=[False, False])
        sdf = sdf.reset_index(drop=True)
    return sdf


def build_sector_board(bhav_df, syms, sec_map):
    if not syms:
        return pd.DataFrame()
    sdf = bhav_df[bhav_df["SYMBOL"].isin(syms)].copy()
    if sdf.empty:
        return pd.DataFrame()
    sdf["Sector"] = sdf["SYMBOL"].map(sec_map).fillna("Other")
    rows = []
    for sec, g in sdf.groupby("Sector"):
        if sec == "Other" or len(g) < 3:
            continue
        adv = int((g["CHG_%"] > 0).sum())
        dec = int((g["CHG_%"] < 0).sum())
        tot = len(g)
        br = (adv / tot) * 100.0
        avg_c = float(g["CHG_%"].mean())
        best = g.sort_values("CHG_%", ascending=False).iloc[0]

        if avg_c >= 1.0 and br >= 65:
            st_lbl = "🟢 Strong Bullish"
        elif avg_c > 0.2 and br >= 52:
            st_lbl = "🟢 Bullish"
        elif avg_c <= -1.0 and br <= 35:
            st_lbl = "🔴 Strong Bearish"
        elif avg_c < -0.2 and br <= 48:
            st_lbl = "🔴 Bearish"
        else:
            st_lbl = "🟡 Mixed / Sideways"

        rows.append({
            "Sector": sec,
            "Status": st_lbl,
            "Avg Chg %": round(avg_c, 2),
            "Breadth %": round(br, 1),
            "Adv / Dec": f"{adv} / {dec}",
            "Avg Deliv %": round(float(g["DELIV_PER"].mean()), 1),
            "Turnover (₹ Cr)": round(float(g["TURNOVER_CR"].sum()), 0),
            "Top Stock": f"{best['SYMBOL']} ({best['CHG_%']:+.1f}%)",
            "Stocks": tot,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["Avg Chg %", "Breadth %"], ascending=[False, False])
        out = out.reset_index(drop=True)
    return out


# ---------------------------------------------------
# 6. HILEGA MILEGA + BB SCANNER & CHARTS
# ---------------------------------------------------
def run_hm_scans(
    data_map, sec_map, direction, avoid_sq, min_bb,
    min_gap, adv_lb, fresh_win, capital, risk_pct
):
    fresh_l, mom_l, adv_l, exit_l = [], [], [], []
    cache = {}
    bull = direction == "Bullish (Long)"
    max_risk = capital * (risk_pct / 100.0)

    for sym, raw_df in data_map.items():
        try:
            d = add_indicators(raw_df)
            req = ["hm_rsi", "hm_ema3", "hm_wma21", "bb_mid", "bb_q25"]
            if len(d) < max(60, adv_lb + 25) or d[req].iloc[-4:].isna().any().any():
                continue
            cache[sym] = d.tail(150).copy()
            c, p1, p2 = d.iloc[-1], d.iloc[-2], d.iloc[-3]

            close = float(c["Close"])
            opn, low, high = float(c["Open"]), float(c["Low"]), float(c["High"])
            p_close = float(p1["Close"])
            chg = ((close - p_close) / p_close * 100.0) if p_close else 0.0

            rsi, ema3, wma21 = float(c["hm_rsi"]), float(c["hm_ema3"]), float(c["hm_wma21"])
            bb_mid = float(c["bb_mid"])
            bb_up, bb_lo = float(c["bb_upper"]), float(c["bb_lower"])
            bb_w, bb_q = float(c["bb_w"]), float(c["bb_q25"])
            vx = float(c["vol_ratio"]) if pd.notna(c["vol_ratio"]) else 1.0

            ok_sq = (not avoid_sq) or not (bb_w < bb_q or bb_w < min_bb)

            def calc_qty(sl_p):
                dist = (close - sl_p) if bull else (sl_p - close)
                if dist <= 0:
                    return 0.0, 0
                return round(dist, 2), int(max_risk // dist)

            base = {
                "SYMBOL": sym,
                "Sector": sec_map.get(sym, "Other"),
                "LTP (₹)": round(close, 2),
                "Chg %": round(chg, 2),
                "RSI(9)": round(rsi, 1),
                "EMA(3)": round(ema3, 1),
                "WMA(21)": round(wma21, 1),
                "20 SMA (₹)": round(bb_mid, 2),
                "BB W%": round(bb_w, 2),
                "Vol x": round(vx, 2),
                "Candle Pattern": detect_candle(d),
                "Chart": tv_link(sym),
            }

            if bull:
                sl_v = round(min(bb_mid, low), 2) if close > bb_mid else round(low, 2)
                r_sh, qty = calc_qty(sl_v)
                tgt = round(close + 2 * r_sh, 2) if r_sh > 0 else round(bb_up, 2)
                prev_sl = d.iloc[-(fresh_win + 1) : -1]
                was_lo = (prev_sl["hm_rsi"] <= 50).any() or (prev_sl["hm_ema3"] <= 50).any()
                if (ok_sq and rsi > 50 and ema3 > 50 and was_lo
                        and close > bb_mid and close > opn and rsi < 78):
                    tag = "🟢 Fresh + Add-On (WMA>50)" if wma21 > 50 else "🟢 Fresh Entry"
                    fresh_l.append({
                        **base, "Setup": tag, "SL (₹)": sl_v,
                        "1:2 Target (₹)": tgt, "BB Upper (₹)": round(bb_up, 2), "Qty": qty,
                    })

                gap = rsi - wma21
                if (ok_sq and rsi > 50 and ema3 > 50 and wma21 > 50
                        and rsi > ema3 > wma21 and gap >= min_gap and close > bb_mid):
                    _, qm = calc_qty(bb_mid)
                    mom_l.append({
                        **base, "Spread": round(gap, 1), "SL (20 SMA)": round(bb_mid, 2),
                        "BB Upper (₹)": round(bb_up, 2), "Qty": qm,
                    })

                pb_all = d.iloc[-(adv_lb + 1) :]
                pb_prev = d.iloc[-(adv_lb + 1) : -1]
                held = float(pb_all["hm_wma21"].min()) >= 50.0
                dipped = (pb_prev["hm_rsi"] < 50.0).any()
                x_up = rsi > wma21 and (
                    float(p1["hm_rsi"]) <= float(p1["hm_wma21"])
                    or float(p2["hm_rsi"]) <= float(p2["hm_wma21"])
                )
                if ok_sq and held and dipped and x_up and close > opn:
                    p_hi = float(d["High"].iloc[-25:-1].max())
                    up_pct = ((p_hi - close) / close) * 100.0
                    adv_l.append({
                        **base, "Prev High (₹)": round(p_hi, 2),
                        "Upside %": round(up_pct, 2), "SL (₹)": sl_v, "Qty": qty,
                    })

                if rsi >= 85 and wma21 > rsi:
                    exit_l.append({**base, "Alert": "🟡 Top Warning (Book Partial)"})
                elif (close < bb_mid and rsi < 50
                      and (p_close >= float(p1["bb_mid"]) or float(p1["hm_rsi"]) >= 50)):
                    exit_l.append({**base, "Alert": "🔴 Full Exit (<20 SMA & 50)"})
            else:
                sl_v = round(max(bb_mid, high), 2) if close < bb_mid else round(high, 2)
                r_sh, qty = calc_qty(sl_v)
                tgt = round(close - 2 * r_sh, 2) if r_sh > 0 else round(bb_lo, 2)
                prev_sl = d.iloc[-(fresh_win + 1) : -1]
                was_hi = (prev_sl["hm_rsi"] >= 50).any() or (prev_sl["hm_ema3"] >= 50).any()
                if (ok_sq and rsi < 50 and ema3 < 50 and was_hi
                        and close < bb_mid and close < opn and rsi > 22):
                    tag = "🔴 Fresh Short + Add" if wma21 < 50 else "🔴 Fresh Short"
                    fresh_l.append({
                        **base, "Setup": tag, "SL (₹)": sl_v,
                        "1:2 Target (₹)": tgt, "BB Lower (₹)": round(bb_lo, 2), "Qty": qty,
                    })

                gap = wma21 - rsi
                if (ok_sq and rsi < 50 and ema3 < 50 and wma21 < 50
                        and rsi < ema3 < wma21 and gap >= min_gap and close < bb_mid):
                    _, qm = calc_qty(bb_mid)
                    mom_l.append({
                        **base, "Spread": round(gap, 1), "SL (20 SMA)": round(bb_mid, 2),
                        "BB Lower (₹)": round(bb_lo, 2), "Qty": qm,
                    })

                pb_all = d.iloc[-(adv_lb + 1) :]
                pb_prev = d.iloc[-(adv_lb + 1) : -1]
                held = float(pb_all["hm_wma21"].max()) <= 50.0
                spiked = (pb_prev["hm_rsi"] > 50.0).any()
                x_dn = rsi < wma21 and (
                    float(p1["hm_rsi"]) >= float(p1["hm_wma21"])
                    or float(p2["hm_rsi"]) >= float(p2["hm_wma21"])
                )
                if ok_sq and held and spiked and x_dn and close < opn:
                    p_lo = float(d["Low"].iloc[-25:-1].min())
                    dn_pct = ((close - p_lo) / close) * 100.0
                    adv_l.append({
                        **base, "Prev Low (₹)": round(p_lo, 2),
                        "Down %": round(dn_pct, 2), "SL (₹)": sl_v, "Qty": qty,
                    })

                if rsi <= 15 and wma21 < rsi:
                    exit_l.append({**base, "Alert": "🟡 Bottom Warning (Cover)"})
                elif (close > bb_mid and rsi > 50
                      and (p_close <= float(p1["bb_mid"]) or float(p1["hm_rsi"]) <= 50)):
                    exit_l.append({**base, "Alert": "🔴 Cover Exit (>20 SMA & 50)"})
        except Exception:
            continue

    f_df, m_df = pd.DataFrame(fresh_l), pd.DataFrame(mom_l)
    a_df, e_df = pd.DataFrame(adv_l), pd.DataFrame(exit_l)
    if not f_df.empty:
        f_df = f_df.sort_values("Vol x", ascending=False).reset_index(drop=True)
    if not m_df.empty:
        m_df = m_df.sort_values("Spread", ascending=False).reset_index(drop=True)
    if not a_df.empty:
        scol = "Upside %" if bull else "Down %"
        a_df = a_df.sort_values(scol, ascending=False).reset_index(drop=True)
    if not e_df.empty:
        e_df = e_df.sort_values("Alert").reset_index(drop=True)
    return f_df, m_df, a_df, e_df, cache


def plot_hm_chart(sub_df, symbol, interval, bars=80):
    sub = sub_df.tail(bars).copy()
    xf = "%d-%b %H:%M" if interval == "1h" else "%d-%b-%y"
    xl = sub.index.strftime(xf).tolist()
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.6, 0.4],
        subplot_titles=(
            f"{symbol} ({interval}) - Bollinger Bands (20, 2)",
            "Hilega Milega (RSI 9 | 3 EMA | 21 WMA)",
        ),
    )
    fig.add_trace(
        go.Scatter(x=xl, y=sub["bb_upper"], line=dict(color="gray", width=1),
                   showlegend=False),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=sub["bb_lower"], line=dict(color="gray", width=1),
                   fill="tonexty", fillcolor="rgba(148,163,184,0.12)",
                   showlegend=False),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=sub["bb_mid"], line=dict(color="#f59e0b", width=1.6),
                   name="20 SMA"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Candlestick(x=xl, open=sub["Open"], high=sub["High"],
                       low=sub["Low"], close=sub["Close"], name="Price",
                       increasing_line_color="#22c55e",
                       decreasing_line_color="#ef4444"),
        row=1, col=1,
    )
    rv = sub["hm_rsi"].to_numpy()
    m50 = np.full(len(xl), 50.0)
    fig.add_trace(
        go.Scatter(x=xl, y=m50, line=dict(width=0), hoverinfo="skip",
                   showlegend=False),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=np.where(rv >= 50, rv, 50.0), line=dict(width=0),
                   fill="tonexty", fillcolor="rgba(236,72,153,0.22)",
                   hoverinfo="skip", showlegend=False),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=m50, line=dict(width=0), hoverinfo="skip",
                   showlegend=False),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=np.where(rv < 50, rv, 50.0), line=dict(width=0),
                   fill="tonexty", fillcolor="rgba(59,130,246,0.22)",
                   hoverinfo="skip", showlegend=False),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=m50, line=dict(color="#94a3b8", width=1, dash="dash"),
                   showlegend=False),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=sub["hm_rsi"], line=dict(color="#f1f5f9", width=1.8),
                   name="RSI 9"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=sub["hm_ema3"], line=dict(color="#22c55e", width=1.6),
                   name="3 EMA"),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=xl, y=sub["hm_wma21"], line=dict(color="#ef4444", width=1.8),
                   name="21 WMA"),
        row=2, col=1,
    )
    fig.update_layout(
        template="plotly_dark", height=580,
        margin=dict(l=10, r=10, t=40, b=15),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=1, xanchor="right"),
    )
    fig.update_xaxes(type="category", nticks=10)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig


def plot_sector_chart(sec_df):
    sdf = sec_df.sort_values("Avg Chg %", ascending=True).copy()
    cols = ["#22c55e" if v >= 0 else "#ef4444" for v in sdf["Avg Chg %"]]
    fig = go.Figure(go.Bar(
        x=sdf["Avg Chg %"], y=sdf["Sector"], orientation="h",
        marker_color=cols,
        text=[f"{v:+.2f}%" for v in sdf["Avg Chg %"]],
        textposition="outside",
    ))
    fig.update_layout(
        template="plotly_dark",
        height=max(320, len(sdf) * 26),
        margin=dict(l=10, r=40, t=20, b=15),
        xaxis_title="Avg Sector Change (%)",
    )
    return fig


# ---------------------------------------------------
# 7. PARALLEL FUNDAMENTALS FETCHER
# ---------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_one_fund(sym):
    try:
        info = yf.Ticker(f"{sym}.NS").info or {}
        mcap = info.get("marketCap")
        roe = info.get("returnOnEquity")
        dte = info.get("debtToEquity")
        rev = info.get("revenueGrowth")
        pe = info.get("trailingPE")
        sc = 0
        if roe is not None and roe >= 0.15:
            sc += 1
        if dte is not None and dte <= 80:
            sc += 1
        if rev is not None and rev >= 0.10:
            sc += 1
        if pe is not None and 0 < pe <= 45:
            sc += 1
        tag = "🟢 Strong" if sc >= 3 else ("🟡 Average" if sc == 2 else "🔴 Weak")
        return {
            "SYMBOL": sym,
            "MCap (₹ Cr)": round(mcap / 1e7, 0) if mcap else np.nan,
            "Fundamentals": tag,
            "ROE %": round(roe * 100, 1) if roe is not None else np.nan,
            "D/E": round(dte / 100, 2) if dte is not None else np.nan,
            "PE": round(pe, 1) if pe is not None else np.nan,
            "Sales Gr %": round(rev * 100, 1) if rev is not None else np.nan,
            "Score": sc,
        }
    except Exception:
        return None


def fetch_funds_batch(symbols, workers=8):
    out = []
    prog = st.progress(0.0, text=f"Fundamentals load ({len(symbols)} stocks)...")
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one_fund, s) for s in symbols]
        for f in as_completed(futs):
            r = f.result()
            if r:
                out.append(r)
            done += 1
            prog.progress(done / max(len(symbols), 1))
    prog.empty()
    return pd.DataFrame(out)


# ---------------------------------------------------
# 8. AUTO LIVE NEWS (NO TYPING NEEDED)
# ---------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def fetch_rss(query, lang="hi", limit=15):
    q = urllib.parse.quote(query)
    if lang == "hi":
        url = f"https://news.google.com/rss/search?q={q}&hl=hi&gl=IN&ceid=IN:hi"
    else:
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    items = []
    try:
        res = requests.get(url, headers=RSS_HDR, timeout=10)
        res.raise_for_status()
        root = ET.fromstring(res.content)
        for it in root.findall(".//item")[:limit]:
            raw_t = (it.find("title").text or "").strip()
            link = (it.find("link").text or "").strip()
            pub = it.find("pubDate").text if it.find("pubDate") is not None else ""
            src, title = "", raw_t
            if " - " in raw_t:
                title, src = raw_t.rsplit(" - ", 1)
                title, src = title.strip(), src.strip()
            try:
                dt = parsedate_to_datetime(pub).astimezone(IST)
                ts, dstr = dt.timestamp(), dt.strftime("%d %b, %I:%M %p IST")
            except Exception:
                ts, dstr = 0.0, pub[:16]
            if title and link:
                items.append({
                    "title": title, "source": src,
                    "link": link, "date": dstr, "ts": ts,
                })
    except Exception:
        pass
    return items


@st.cache_data(ttl=900, show_spinner=False)
def fetch_auto_news():
    feeds = {
        "Buzzing Stocks (Hindi)": (
            "शेयर बाजार आज ताजा खबर OR चर्चित शेयर NSE BSE", "hi", 18
        ),
        "Results & Orders (Hindi)": (
            "कंपनी तिमाही नतीजे OR नया ऑर्डर OR ब्लॉक डील शेयर", "hi", 15
        ),
        "Guidance & Order Book (EN)": (
            'when:2d (NSE OR BSE) ("order win" OR "guidance" OR "quarterly results")',
            "en", 15,
        ),
        "IPO News (Hindi)": (
            "IPO न्यूज GMP अलॉटमेंट लिस्टिंग आज", "hi", 12
        ),
    }
    seen = set()
    by_cat, all_list = {}, []
    for cat, (q, lang, lim) in feeds.items():
        rows = sorted(fetch_rss(q, lang, lim), key=lambda x: x["ts"], reverse=True)
        uniq = []
        for r in rows:
            key = re.sub(r"\W+", "", r["title"].lower())[:60]
            if key not in seen:
                seen.add(key)
                rec = {**r, "category": cat}
                uniq.append(rec)
                all_list.append(rec)
        by_cat[cat] = uniq
    all_list.sort(key=lambda x: x["ts"], reverse=True)
    return by_cat, all_list


def render_news(items):
    if not items:
        st.info("Abhi taza news nahi mili. Refresh dabayein.")
        return
    for n in items:
        src = f" • {n['source']}" if n["source"] else ""
        cat = f"{n['category']} | " if n.get("category") else ""
        st.markdown(
            f"- **[{n['title']}]({n['link']})**  \n"
            f"  <small>{cat}{n['date']}{src}</small>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------
# 9. IPO GMP SCRAPER
# ---------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_gmp_table(url):
    try:
        res = requests.get(url, headers=RSS_HDR, timeout=12)
        if res.status_code == 200:
            tables = pd.read_html(io.StringIO(res.text))
            if tables:
                tables.sort(key=lambda t: len(t), reverse=True)
                return tables[0]
    except Exception:
        pass
    return None


# ---------------------------------------------------
# MAIN APP LOAD
# ---------------------------------------------------
st.title("📈 My Personal NSE Pro Scanner")
st.caption(
    "Main Board • Zero-ETF Delivery • Full Nifty 500 • "
    "Hilega Milega + BB • Auto Live News"
)

with st.spinner("NSE Bhavcopy, ETF Filter aur Nifty 500 load ho raha hai..."):
    bhav_df, data_date, etf_removed, eq_ok = fetch_bhavcopy()
    n500_syms, sec_map = fetch_nifty_list("ind_nifty500list.csv")

if bhav_df is None or bhav_df.empty:
    st.error("NSE server se data nahi mila. Thodi der baad refresh karein.")
    st.stop()

if not n500_syms:
    n500_syms = bhav_df.sort_values(
        "TURNOVER_CR", ascending=False
    )["SYMBOL"].head(500).tolist()
    st.warning("Nifty 500 CSV nahi mili; Top 500 Turnover Pure Equities load hui.")

bhav_map = bhav_df.set_index("SYMBOL")[
    ["CHG_%", "DELIV_PER", "TURNOVER_CR", "CLOSE_PRICE"]
].to_dict("index")
sec_board = build_sector_board(bhav_df, n500_syms, sec_map)
filtered = bhav_df.copy()

mode_txt = "EQUITY_L + ETF List Verified" if eq_ok else "Regex ETF Filter"
st.success(
    f"Data Date: **{data_date}** | Pure Equities: **{len(bhav_df)}** | "
    f"ETFs Hataye: **{etf_removed}** ({mode_txt}) | "
    f"Nifty 500: **{len(n500_syms)}**"
)

n500_hist = download_universe(n500_syms, "1y", "1d", 50, "Nifty 500")
n500_snap = build_snapshot(n500_hist, bhav_map, sec_map)
news_cats, news_all = fetch_auto_news()

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🏠 Main Board",
    "🔥 Delivery & Gainers",
    "🎯 Deep Patterns (500)",
    "⚡ Hilega Milega + BB",
    "💎 Fundamentals",
    "📰 Auto Live News",
    "📢 IPO GMP",
])

# === TAB 1: MAIN BOARD ===
with tab1:
    nb = bhav_df[bhav_df["SYMBOL"].isin(n500_syms)]
    adv_c = int((nb["CHG_%"] > 0).sum())
    dec_c = int((nb["CHG_%"] < 0).sum())
    top_sec = (
        f"{sec_board.iloc[0]['Sector']} ({sec_board.iloc[0]['Avg Chg %']:+.2f}%)"
        if not sec_board.empty else "—"
    )
    mom_c = (
        int(((n500_snap["Mom Score"] >= 65) & (n500_snap["Chg %"] > 0)).sum())
        if not n500_snap.empty else 0
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Nifty 500 Adv / Dec", f"{adv_c} / {dec_c}")
    k2.metric("Momentum (Score>=65)", mom_c)
    k3.metric("Top Bullish Sector", top_sec)
    k4.metric("ETFs Blocked", etf_removed)

    st.subheader("🧭 Bullish / Bearish Sectors (Nifty 500)")
    if not sec_board.empty:
        sc1, sc2 = st.columns([1.35, 1.0]) if PLOTLY_OK else (st.container(), None)
        with sc1:
            sec_cols = [
                "Sector", "Status", "Avg Chg %", "Breadth %",
                "Adv / Dec", "Avg Deliv %", "Turnover (₹ Cr)",
                "Top Stock", "Stocks",
            ]
            st.dataframe(
                make_styled(sec_board[sec_cols], badges=["Status"], signed=["Avg Chg %"]),
                hide_index=True,
                use_container_width=True,
            )
        if PLOTLY_OK and sc2 is not None:
            with sc2:
                st.plotly_chart(plot_sector_chart(sec_board), use_container_width=True)
    else:
        st.info("Sector data abhi load nahi hua.")

    st.divider()
    st.subheader("🚀 Aaj ke Top Momentum Stocks + Candle Patterns")
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        mb_mode = st.radio(
            "Filter:",
            ["🟢 Bullish Momentum", "🕯️ Candle + Momentum", "🔴 Bearish Weakness"],
        )
    with mc2:
        s_opts = ["All Sectors"] + sorted(
            sec_board["Sector"].tolist() if not sec_board.empty else []
        )
        mb_sec = st.selectbox("Sector Filter:", s_opts)
    with mc3:
        mb_lim = st.slider("Kitne stocks dikhayein?", 20, 150, 50, step=10)

    if not n500_snap.empty:
        vdf = n500_snap.copy()
        if mb_sec != "All Sectors":
            vdf = vdf[vdf["Sector"] == mb_sec]
        if mb_mode == "🟢 Bullish Momentum":
            vdf = vdf[vdf["Chg %"] > 0].sort_values(
                ["Mom Score", "Chg %"], ascending=[False, False]
            )
        elif mb_mode == "🕯️ Candle + Momentum":
            vdf = vdf[(vdf["Candle Pattern"] != "—") & (vdf["Chg %"] > 0)]
            vdf = vdf.sort_values(["Mom Score", "Chg %"], ascending=[False, False])
        else:
            vdf = vdf[vdf["Chg %"] < 0].sort_values(
                ["Mom Score", "Chg %"], ascending=[True, True]
            )

        mcols = [
            "SYMBOL", "Sector", "Price (₹)", "Chg %", "Deliv %",
            "Turn (₹ Cr)", "Mom Score", "EMA 20/50", "HM Signal",
            "Candle Pattern", "Chart Pattern", "Entry Setup",
            "Vol x", "RSI(9)", "Chart",
        ]
        st.caption(f"Total Matches: **{len(vdf)}** (showing {min(mb_lim, len(vdf))})")
        st.dataframe(
            make_styled(
                vdf[mcols].head(mb_lim),
                badges=[
                    "EMA 20/50", "HM Signal", "Candle Pattern",
                    "Chart Pattern", "Entry Setup",
                ],
                signed=["Chg %"],
                rsis=["RSI(9)"],
            ),
            column_config={"Chart": st.column_config.LinkColumn("Chart", display_text="Open TV")},
            hide_index=True,
            use_container_width=True,
        )

    st.divider()
    st.subheader("📰 Latest News Headlines (Auto-Updated)")
    render_news(news_all[:6])

# === TAB 2: DELIVERY & GAINERS (ZERO ETF) ===
with tab2:
    st.subheader("🔥 Pure Equity Delivery, Gainers & Losers (Zero ETFs)")
    dc1, dc2 = st.columns([1.4, 1.0])
    with dc1:
        view_type = st.radio(
            "View chunein:",
            ["High Delivery + ₹ Cr", "Top 50 Gainers", "Top 50 Losers"],
            horizontal=True,
        )
    with dc2:
        deliv_univ = st.radio(
            "Stock List:",
            ["All Pure Equities", "Sirf Nifty 500"],
            horizontal=True,
        )

    bd = bhav_df.copy()
    if deliv_univ == "Sirf Nifty 500":
        bd = bd[bd["SYMBOL"].isin(n500_syms)].copy()
    bd["Sector"] = bd["SYMBOL"].map(sec_map).fillna("—")

    if view_type == "High Delivery + ₹ Cr":
        c1, c2, c3 = st.columns(3)
        with c1:
            min_p = st.number_input("Min Price (₹)", value=50, step=10)
        with c2:
            min_d = st.slider("Min Delivery %", 30, 95, 50)
        with c3:
            min_t = st.number_input("Min Turnover (₹ Cr)", value=10, step=5)
        only_gr = st.checkbox("Sirf Green (Positive %) stocks dikhayein", value=True)
        filtered = bd[
            (bd["CLOSE_PRICE"] >= min_p)
            & (bd["DELIV_PER"] >= min_d)
            & (bd["TURNOVER_CR"] >= min_t)
        ]
        if only_gr:
            filtered = filtered[filtered["CHG_%"] > 0]
        filtered = filtered.sort_values(
            ["DELIV_PER", "TURNOVER_CR"], ascending=[False, False]
        )
        show_df = filtered
    elif view_type == "Top 50 Gainers":
        show_df = bd[bd["TURNOVER_CR"] >= 5].sort_values("CHG_%", ascending=False).head(50)
        filtered = show_df
    else:
        show_df = bd[bd["TURNOVER_CR"] >= 5].sort_values("CHG_%", ascending=True).head(50)
        filtered = show_df

    st.caption(f"Pure Equity Matches: **{len(show_df)}** (ETFs blocked)")
    dcols = [
        "SYMBOL", "Sector", "CLOSE_PRICE", "CHG_%",
        "DELIV_PER", "TURNOVER_CR", "TTL_TRD_QNTY", "Chart",
    ]
    st.dataframe(
        make_styled(show_df[dcols], signed=["CHG_%"]),
        column_config={"Chart": st.column_config.LinkColumn("Chart", display_text="Open TV")},
        hide_index=True,
        use_container_width=True,
    )

# === TAB 3: DEEP PATTERNS (FULL NIFTY 500) ===
with tab3:
    st.subheader("🎯 Deep Patterns • Full Nifty 500 • Candles • EMA 20/50")
    pc1, pc2 = st.columns(2)
    with pc1:
        dp_src = st.radio(
            "Scan Source:",
            ["Nifty 500 (Full)", "Tab 2 Delivery (All)", "Custom Watchlist"],
            horizontal=True,
        )
    with pc2:
        dp_flt = st.selectbox(
            "Pattern Filter:",
            [
                "Sab Matching (All)",
                "Pre-Breakout / Fresh Breakout",
                "Chart Pattern Wale",
                "Bullish Candle Pattern",
                "Bearish Candle Pattern",
                "HM Strong Momentum",
                "Bullish EMA (20>50)",
                "Bearish EMA (20<50)",
            ],
        )

    if dp_src == "Nifty 500 (Full)":
        dp_df = n500_snap.copy()
    elif dp_src == "Tab 2 Delivery (All)":
        dsyms = filtered["SYMBOL"].tolist()
        in_n = n500_snap[n500_snap["SYMBOL"].isin(dsyms)]
        known = set(n500_snap["SYMBOL"].tolist())
        miss = [s for s in dsyms if s not in known][:150]
        if miss:
            ex_h = download_universe(miss, "1y", "1d", 50, "Extra Delivery")
            ex_s = build_snapshot(ex_h, bhav_map, sec_map)
            dp_df = pd.concat([in_n, ex_s], ignore_index=True)
        else:
            dp_df = in_n.copy()
    else:
        c_txt = st.text_area(
            "NSE Symbols (comma laga kar):",
            value="HAL, BEL, GRSE, HAVELLS, KOTAKBANK, DEEPAKNTR, PARAS",
            height=70,
        )
        csyms = [
            s.strip().upper().replace(".NS", "")
            for s in c_txt.replace("\n", ",").split(",") if s.strip()
        ]
        if st.button("🔍 Scan Custom Watchlist", type="primary"):
            ch = download_universe(csyms, "1y", "1d", 50, "Custom")
            st.session_state["custom_dp"] = build_snapshot(ch, bhav_map, sec_map)
        dp_df = st.session_state.get("custom_dp", pd.DataFrame())

    if not dp_df.empty:
        if dp_flt == "Pre-Breakout / Fresh Breakout":
            dp_df = dp_df[dp_df["Entry Setup"].str.contains("Breakout", na=False)]
        elif dp_flt == "Chart Pattern Wale":
            dp_df = dp_df[dp_df["Chart Pattern"] != "—"]
        elif dp_flt == "Bullish Candle Pattern":
            dp_df = dp_df[dp_df["Candle Pattern"].str.contains("🟢", na=False)]
        elif dp_flt == "Bearish Candle Pattern":
            dp_df = dp_df[dp_df["Candle Pattern"].str.contains("🔴", na=False)]
        elif dp_flt == "HM Strong Momentum":
            dp_df = dp_df[dp_df["HM Signal"] == "🟢 Strong Momentum"]
        elif dp_flt == "Bullish EMA (20>50)":
            dp_df = dp_df[dp_df["EMA 20/50"].str.contains("🟢", na=False)]
        elif dp_flt == "Bearish EMA (20<50)":
            dp_df = dp_df[dp_df["EMA 20/50"].str.contains("🔴", na=False)]

        st.caption(f"Total Matching Stocks: **{len(dp_df)}**")
        dp_cols = [
            "SYMBOL", "Sector", "Price (₹)", "Chg %", "Deliv %",
            "Turn (₹ Cr)", "Mom Score", "EMA 20/50", "HM Signal",
            "Entry Setup", "Chart Pattern", "Candle Pattern",
            "RSI(14)", "Vol x", "Chart",
        ]
        st.dataframe(
            make_styled(
                dp_df[dp_cols],
                badges=[
                    "EMA 20/50", "HM Signal", "Entry Setup",
                    "Chart Pattern", "Candle Pattern",
                ],
                signed=["Chg %"],
                rsis=["RSI(14)"],
            ),
            column_config={"Chart": st.column_config.LinkColumn("Chart", display_text="Open TV")},
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Is filter mein abhi match nahi mila.")

# === TAB 4: HILEGA MILEGA + BB ===
with tab4:
    st.subheader("⚡ Hilega Milega + Bollinger Bands (Nifty 500)")
    st.caption("RSI(9) • 3 EMA • 21 WMA • BB(20, 2) • Candle Pattern")

    hc1, hc2, hc3 = st.columns(3)
    with hc1:
        hm_src = st.selectbox(
            "HM Stock Source",
            ["Nifty 500 (Full)", "Nifty 200", "Nifty 50", "Custom Watchlist"],
            index=0,
        )
    with hc2:
        hm_dir = st.radio(
            "Direction",
            ["Bullish (Long)", "Bearish (Short)"],
            horizontal=True,
        )
    with hc3:
        hm_tf = st.selectbox("Timeframe", ["1d", "1h", "1wk"], index=0)

    pmap = {"1d": "1y", "1h": "3mo", "1wk": "3y"}
    def_bb = {"1d": 4.0, "1h": 1.5, "1wk": 8.0}[hm_tf]
    hm_custom = ""
    if hm_src == "Custom Watchlist":
        hm_custom = st.text_area(
            "HM Watchlist:",
            value="HAL, BEL, GRSE, DEEPAKNTR, PARAS, RELIANCE, TCS, INFY, SBIN",
            height=70,
        )

    with st.expander("⚙️ Advanced Filters & Position Sizing"):
        x1, x2, x3 = st.columns(3)
        with x1:
            hm_sq = st.checkbox("Avoid BB Squeeze (Sideways)", value=True)
            hm_bb = st.slider("Min BB Width (%)", 0.5, 15.0, float(def_bb), 0.5)
        with x2:
            hm_fw = st.slider("Fresh Cross Window", 1, 5, 2)
            hm_gap = st.slider("Min Gap (RSI-WMA)", 2.0, 20.0, 6.0, 1.0)
        with x3:
            hm_lb = st.slider("Pullback Lookback", 6, 25, 12)
            hm_cap = st.number_input(
                "Capital (₹)", min_value=5000, max_value=10000000,
                value=25000, step=5000,
            )
            hm_risk = st.slider("Risk per Trade (%)", 0.5, 5.0, 2.0, 0.5)

    def get_hm_data():
        if hm_src == "Nifty 500 (Full)" and hm_tf == "1d" and n500_hist:
            return n500_hist
        if hm_src == "Nifty 500 (Full)":
            syms = n500_syms
        elif hm_src == "Nifty 200":
            s2, _ = fetch_nifty_list("ind_nifty200list.csv")
            syms = s2 if s2 else n500_syms[:200]
        elif hm_src == "Nifty 50":
            s5, _ = fetch_nifty_list("ind_nifty50list.csv")
            syms = s5 if s5 else n500_syms[:50]
        else:
            syms = list(dict.fromkeys([
                t.strip().upper().replace(".NS", "")
                for t in hm_custom.replace("\n", ",").split(",") if t.strip()
            ]))
        return download_universe(syms, pmap[hm_tf], hm_tf, 50, hm_src)

    run_btn = st.button("🚀 Run Hilega Milega Scan", type="primary")
    auto_go = (
        ("hm_res" not in st.session_state)
        and (hm_src == "Nifty 500 (Full)")
        and (hm_tf == "1d")
        and bool(n500_hist)
    )
    if run_btn or auto_go:
        hd = get_hm_data()
        hf, hm, ha, he, hcache = run_hm_scans(
            hd, sec_map, hm_dir, hm_sq, hm_bb,
            hm_gap, hm_lb, hm_fw, float(hm_cap), float(hm_risk),
        )
        st.session_state["hm_res"] = {
            "fresh": hf, "mom": hm, "adv": ha, "exit": he,
            "cache": hcache, "tf": hm_tf, "n": len(hcache),
        }

    if "hm_res" in st.session_state:
        hr = st.session_state["hm_res"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Scanned", hr["n"])
        m2.metric("Fresh Entry", len(hr["fresh"]))
        m3.metric("Momentum", len(hr["mom"]))
        m4.metric("Adv Breakout", len(hr["adv"]))
        m5.metric("Exit / Alerts", len(hr["exit"]))

        ht1, ht2, ht3, ht4, ht5 = st.tabs([
            "🟢 Fresh Entry",
            "🔥 Momentum",
            "⚡ Adv Breakout",
            "⚠️ Exit / Alerts",
            "📊 Chart Viewer",
        ])

        hm_tabs = [
            (
                ht1,
                "fresh",
                "RSI(9) & 3 EMA fresh 50 cross + 20 SMA filter.",
                "Koi Fresh Entry setup nahi mila.",
            ),
            (
                ht2,
                "mom",
                "Teeno lines 50 ke same side aur gap aligned.",
                "Koi Strong Momentum stock nahi mila.",
            ),
            (
                ht3,
                "adv",
                "Pullback mein 21 WMA 50 par hold, RSI wapas cross.",
                "Koi Advanced Breakout candidate nahi mila.",
            ),
            (
                ht4,
                "exit",
                "Top/Bottom Warning aur Full Exit alerts.",
                "Abhi koi Exit alert nahi hai.",
            ),
        ]

        for t_obj, k_name, cap_txt, emp_txt in hm_tabs:
            with t_obj:
                st.caption(cap_txt)
                tdf = hr[k_name]
                if tdf.empty:
                    st.info(emp_txt)
                else:
                    st.dataframe(
                        make_styled(
                            tdf,
                            badges=["Setup", "Alert", "Candle Pattern"],
                            signed=["Chg %", "Upside %", "Down %"],
                            rsis=["RSI(9)"],
                        ),
                        column_config={
                            "Chart": st.column_config.LinkColumn("Chart", display_text="Open TV")
                        },
                        hide_index=True,
                        use_container_width=True,
                    )

        with ht5:
            if not PLOTLY_OK:
                st.warning("Chart ke liye requirements.txt mein plotly add karein.")
            else:
                found = sorted(
                    set(hr["fresh"]["SYMBOL"].tolist() if not hr["fresh"].empty else [])
                    | set(hr["mom"]["SYMBOL"].tolist() if not hr["mom"].empty else [])
                    | set(hr["adv"]["SYMBOL"].tolist() if not hr["adv"].empty else [])
                    | set(hr["exit"]["SYMBOL"].tolist() if not hr["exit"].empty else [])
                )
                pool = found if found else sorted(hr["cache"].keys())
                if pool:
                    pick = st.selectbox("Chart Stock Chunein", pool)
                    nbars = st.slider("Candles Dikhao", 40, 150, 80)
                    fig = plot_hm_chart(hr["cache"][pick], pick, hr["tf"], nbars)
                    st.plotly_chart(fig, use_container_width=True)

# === TAB 5: FUNDAMENTALS ===
with tab5:
    st.subheader("💎 Strong Fundamental Stocks (MCap in ₹ Cr)")
    f_src = st.radio(
        "Fundamental Source:",
        ["Top 60 Momentum", "Nifty 50", "Nifty 500 (Full)", "Custom Watchlist"],
        horizontal=True,
    )
    f_cust = ""
    if f_src == "Custom Watchlist":
        f_cust = st.text_area(
            "Fundamental Watchlist:",
            value="HAL, BEL, GRSE, HAVELLS, DEEPAKNTR, NETWEB, KOTAKBANK, TCS, TITAN",
            height=70,
        )
    only_str = st.checkbox("Sirf 🟢 Strong stocks dikhayein", value=False)

    if st.button("💎 Scan Fundamentals", type="primary"):
        if f_src == "Top 60 Momentum" and not n500_snap.empty:
            fsyms = n500_snap["SYMBOL"].head(60).tolist()
        elif f_src == "Nifty 50":
            s50, _ = fetch_nifty_list("ind_nifty50list.csv")
            fsyms = s50 if s50 else n500_syms[:50]
        elif f_src == "Nifty 500 (Full)":
            fsyms = n500_syms
        else:
            fsyms = [
                s.strip().upper().replace(".NS", "")
                for s in f_cust.replace("\n", ",").split(",") if s.strip()
            ]
        fdf = fetch_funds_batch(fsyms, workers=8)
        if not fdf.empty and not n500_snap.empty:
            mcols = [
                "SYMBOL", "Sector", "Price (₹)", "EMA 20/50",
                "HM Signal", "Candle Pattern", "Chart",
            ]
            fdf = fdf.merge(n500_snap[mcols], on="SYMBOL", how="left")
        if not fdf.empty:
            fdf["Sector"] = fdf["Sector"].fillna(fdf["SYMBOL"].map(sec_map)).fillna("—")
            fdf["Chart"] = fdf["Chart"].fillna(fdf["SYMBOL"].apply(tv_link))
            st.session_state["fund_res"] = fdf

    if "fund_res" in st.session_state:
        fsh = st.session_state["fund_res"].copy()
        if only_str:
            fsh = fsh[fsh["Fundamentals"] == "🟢 Strong"]
        fsh = fsh.sort_values(["Score", "MCap (₹ Cr)"], ascending=[False, False])
        fc = [
            c for c in [
                "SYMBOL", "Sector", "Price (₹)", "MCap (₹ Cr)", "Fundamentals",
                "ROE %", "D/E", "PE", "Sales Gr %", "EMA 20/50",
                "HM Signal", "Candle Pattern", "Chart",
            ] if c in fsh.columns
        ]
        st.caption(f"Total Stocks: **{len(fsh)}**")
        st.dataframe(
            make_styled(
                fsh[fc],
                badges=["Fundamentals", "EMA 20/50", "HM Signal", "Candle Pattern"],
            ),
            column_config={"Chart": st.column_config.LinkColumn("Chart", display_text="Open TV")},
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Source chunein aur Scan Fundamentals dabayein.")

# === TAB 6: AUTO LIVE NEWS ===
with tab6:
    nh1, nh2 = st.columns([4, 1])
    with nh1:
        st.subheader("📰 Auto-Updated Market News (No Typing Needed)")
        st.caption("Har 15 min mein sabhi stocks ki taza Hindi/EN news auto-update.")
    with nh2:
        if st.button("🔄 Refresh News", use_container_width=True):
            fetch_rss.clear()
            fetch_auto_news.clear()
            st.rerun()

    na, nb_t, nr, ng, ni = st.tabs([
        "🔥 Sabhi Latest",
        "🇮🇳 Buzzing",
        "📈 Results & Orders",
        "📢 Guidance (EN)",
        "🚀 IPO News",
    ])
    with na:
        render_news(news_all[:30])
    with nb_t:
        render_news(news_cats.get("Buzzing Stocks (Hindi)", []))
    with nr:
        render_news(news_cats.get("Results & Orders (Hindi)", []))
    with ng:
        render_news(news_cats.get("Guidance & Order Book (EN)", []))
    with ni:
        render_news(news_cats.get("IPO News (Hindi)", []))

    st.divider()
    with st.expander("🔍 Optional: Kisi Ek Stock ki News Search Karein"):
        nsym = st.text_input("Stock Symbol (optional):", value="").strip().upper()
        if nsym:
            ca, cb = st.columns(2)
            with ca:
                st.markdown(f"**🇮🇳 {nsym} Hindi News**")
                render_news(fetch_rss(f"{nsym} share news", "hi", 8))
            with cb:
                st.markdown(f"**📢 {nsym} Guidance / Results**")
                q_g = f"{nsym} India guidance OR order book OR quarterly results"
                render_news(fetch_rss(q_g, "en", 8))

# === TAB 7: IPO GMP ===
with tab7:
    st.subheader("📢 IPO GMP Tracker")
    gmp_url = st.text_input(
        "Active IPO GMP Page URL:",
        value="https://www.investorgain.com/report/live-ipo-gmp/331/",
    )
    if st.button("🔄 Fetch Live IPO GMP"):
        with st.spinner("IPO GMP table fetch ho raha hai..."):
            gdf = fetch_gmp_table(gmp_url)
        if gdf is not None and not gdf.empty:
            st.dataframe(gdf, hide_index=True, use_container_width=True)
        else:
            st.warning("Is URL se table fetch nahi ho paya.")

    st.divider()
    st.markdown("**Quick Listing Gain Calculator**")
    c1, c2, c3 = st.columns(3)
    with c1:
        ip = st.number_input("IPO Upper Price Band (₹)", value=100, step=5)
    with c2:
        gv = st.number_input("Current GMP (₹)", value=25, step=5)
    with c3:
        ls = st.number_input("Lot Size (Shares)", value=100, step=10)
    if ip > 0:
        est = ip + gv
        pct = round((gv / ip) * 100, 2)
        profit = gv * ls
        st.info(
            f"Est. Listing: **₹{est:,.2f}** | "
            f"Gain: **{pct:.2f}%** | "
            f"Est. 1 Lot Profit: **₹{profit:,.0f}**"
        )
