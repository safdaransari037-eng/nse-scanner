import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import xml.etree.ElementTree as ET
import urllib.parse
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from datetime import datetime, timedelta, timezone

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

st.set_page_config(page_title="My NSE Pro Scanner", page_icon="📈", layout="wide")

# Streamlit width compatibility guard (avoids deprecation warning on >= 1.50)
try:
    _st_ver = tuple(int(p) for p in st.__version__.split(".")[:2])
except Exception:
    _st_ver = (1, 40)
FULL_W = {"width": "stretch"} if _st_ver >= (1, 50) else {"use_container_width": True}

IST = timezone(timedelta(hours=5, minutes=30))

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

RSS_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

# Fallback regex catching Liquid/ETF/Debt/Gold-Silver funds even if ETF CSV is blocked
ETF_SYMBOL_REGEX = re.compile(
    r"(ETF$|IETF$|BEES$|GOLDCASE$|SILVERCASE$|LIQUIDCASE$|"
    r"^LIQUID|^CASHIETF|^SETF|^GILT|^EBBETF|^LTGILT|^MOGSEC|"
    r"^SDL|^BHARAT22|^CPSEETF|^ICICIB22|^NETF|^MAFANG|^MON100$|^MAHKTECH$|^HNGSNGBEES$)",
    re.IGNORECASE,
)
ETF_NAME_REGEX = re.compile(
    r"(\bETF\b|\bETFS\b|EXCHANGE TRADED|MUTUAL FUND|INDEX FUND|LIQUID FUND|\bREIT\b|\bINVIT\b)",
    re.IGNORECASE,
)

# ---------------------------------------------------
# HELPERS: LINKS & CLEAN COLOR STYLING
# ---------------------------------------------------
def tv_link(symbol):
    tv_sym = str(symbol).strip().upper().replace(".NS", "").replace("&", "_").replace("-", "_")
    return f"https://in.tradingview.com/chart/?symbol=NSE:{urllib.parse.quote(tv_sym)}"

def color_bull_bear(val):
    s = str(val)
    if any(k in s for k in ["🟡", "Warning", "Average", "Sideways", "Mixed", "Doji", "Inside Bar"]):
        return "background-color: rgba(255, 193, 7, 0.20); color: #ffd54f; font-weight: bold;"
    elif any(k in s for k in [
        "🟢", "Bullish", "Strong", "Pre-Breakout", "Fresh Breakout", "Fresh + Add-On",
        "Adv Breakout", "Support", "Hammer", "Morning Star", "White Soldiers",
        "Piercing", "VCP", "Cup", "Double Bottom", "Ascending"
    ]):
        return "background-color: rgba(0, 200, 83, 0.22); color: #00e676; font-weight: bold;"
    elif any(k in s for k in [
        "🔴", "Bearish", "Weak", "Shooting Star", "Hanging Man", "Evening Star",
        "Black Crows", "Dark Cloud", "Double Top", "Descending", "Downtrend",
        "Breakdown", "Exit", "Fresh Short"
    ]):
        return "background-color: rgba(255, 23, 68, 0.22); color: #ff5252; font-weight: bold;"
    return ""

def color_signed_num(val):
    try:
        v = float(val)
        if v > 0:
            return "background-color: rgba(0, 200, 83, 0.16); color: #00e676; font-weight: bold;"
        elif v < 0:
            return "background-color: rgba(255, 23, 68, 0.16); color: #ff5252; font-weight: bold;"
    except Exception:
        pass
    return ""

def color_rsi_val(val):
    try:
        v = float(val)
        if v >= 85 or v <= 15:
            return "background-color: rgba(255, 193, 7, 0.22); color: #ffd54f; font-weight: bold;"
        elif v > 50:
            return "background-color: rgba(0, 200, 83, 0.16); color: #00e676; font-weight: bold;"
        else:
            return "background-color: rgba(59, 130, 246, 0.20); color: #60a5fa; font-weight: bold;"
    except Exception:
        pass
    return ""

def style_clean_table(df_in, badge_cols=None, signed_cols=None, rsi_cols=None, fmt_map=None):
    styler = df_in.style
    if badge_cols:
        cols = [c for c in badge_cols if c in df_in.columns]
        if cols:
            styler = styler.map(color_bull_bear, subset=cols)
    if signed_cols:
        cols = [c for c in signed_cols if c in df_in.columns]
        if cols:
            styler = styler.map(color_signed_num, subset=cols)
    if rsi_cols:
        cols = [c for c in rsi_cols if c in df_in.columns]
        if cols:
            styler = styler.map(color_rsi_val, subset=cols)
    if fmt_map:
        valid_fmt = {k: v for k, v in fmt_map.items() if k in df_in.columns}
        if valid_fmt:
            styler = styler.format(valid_fmt, na_rep="—")
    return styler

COMMON_FMT = {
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
    "RSI": "{:.1f}",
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

# ---------------------------------------------------
# 1. OFFICIAL NSE EQUITY WHITELIST, ETF BLACKLIST & NIFTY 500 + SECTORS
# ---------------------------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nse_equity_and_etf_sets():
    equity_set = set()
    etf_set = set()

    # Genuine listed company equities only
    try:
        r = requests.get(
            "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
            headers=NSE_HEADERS, timeout=12
        )
        if r.status_code == 200 and "SYMBOL" in r.text.upper():
            edf = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
            edf.columns = [c.strip().upper() for c in edf.columns]
            if "SYMBOL" in edf.columns:
                if "SERIES" in edf.columns:
                    edf["SERIES"] = edf["SERIES"].astype(str).str.strip().str.upper()
                    edf = edf[edf["SERIES"] == "EQ"]
                if "NAME OF COMPANY" in edf.columns:
                    is_fund_name = edf["NAME OF COMPANY"].astype(str).apply(lambda x: bool(ETF_NAME_REGEX.search(x)))
                    edf = edf[~is_fund_name]
                equity_set = set(edf["SYMBOL"].dropna().astype(str).str.strip().str.upper())
    except Exception:
        pass

    # Official NSE ETF list
    try:
        r2 = requests.get(
            "https://nsearchives.nseindia.com/content/equities/eq_etfseclist.csv",
            headers=NSE_HEADERS, timeout=12
        )
        if r2.status_code == 200 and "SYMBOL" in r2.text.upper():
            tdf = pd.read_csv(io.StringIO(r2.text), on_bad_lines="skip")
            tdf.columns = [c.strip().upper() for c in tdf.columns]
            if "SYMBOL" in tdf.columns:
                etf_set = set(tdf["SYMBOL"].dropna().astype(str).str.strip().str.upper())
    except Exception:
        pass

    return equity_set, etf_set

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nifty_index_with_sector(index_file="ind_nifty500list.csv"):
    urls = [
        f"https://nsearchives.nseindia.com/content/indices/{index_file}",
        f"https://www.niftyindices.com/IndexConstituent/{index_file}",
    ]
    for url in urls:
        try:
            r = requests.get(url, headers=NSE_HEADERS, timeout=12)
            if r.status_code == 200 and "SYMBOL" in r.text.upper():
                idf = pd.read_csv(io.StringIO(r.text), on_bad_lines="skip")
                idf.columns = [c.strip() for c in idf.columns]
                if "Symbol" not in idf.columns:
                    continue
                idf["Symbol"] = idf["Symbol"].dropna().astype(str).str.strip().str.upper()
                if "Industry" in idf.columns:
                    idf["Industry"] = idf["Industry"].fillna("Other").astype(str).str.strip()
                else:
                    idf["Industry"] = "Other"
                if "Company Name" in idf.columns:
                    idf["Company Name"] = idf["Company Name"].fillna("").astype(str).str.strip()
                else:
                    idf["Company Name"] = ""

                # Remove any stray dummy or ETF ticker
                idf = idf[
                    (idf["Symbol"] != "")
                    & (idf["Symbol"] != "DUMMY")
                    & (~idf["Symbol"].apply(lambda s: bool(ETF_SYMBOL_REGEX.search(s))))
                ].drop_duplicates(subset=["Symbol"])
                if len(idf) >= 25:
                    return (
                        idf["Symbol"].tolist(),
                        dict(zip(idf["Symbol"], idf["Industry"])),
                        dict(zip(idf["Symbol"], idf["Company Name"])),
                    )
        except Exception:
            continue
    return [], {}, {}

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_latest_nse_bhavcopy():
    equity_set, etf_set = fetch_nse_equity_and_etf_sets()
    today = datetime.now(IST)
    for i in range(8):
        check_date = today - timedelta(days=i)
        date_str = check_date.strftime("%d%m%Y")
        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{date_str}.csv"
        try:
            res = requests.get(url, headers=NSE_HEADERS, timeout=12)
            if res.status_code == 200 and "SYMBOL" in res.text:
                raw_df = pd.read_csv(io.StringIO(res.text), on_bad_lines="skip")
                raw_df.columns = raw_df.columns.str.strip()
                raw_df["SYMBOL"] = raw_df["SYMBOL"].astype(str).str.strip().str.upper()
                raw_df["SERIES"] = raw_df["SERIES"].astype(str).str.strip().str.upper()
                raw_df = raw_df[raw_df["SERIES"] == "EQ"].copy()

                num_cols = ["PREV_CLOSE", "CLOSE_PRICE", "TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER"]
                for col in num_cols:
                    raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")
                raw_df.dropna(subset=["PREV_CLOSE", "CLOSE_PRICE", "DELIV_PER"], inplace=True)

                total_raw = len(raw_df)

                # Strict ETF / Liquid / Debt detection
                def is_etf_or_fund(sym):
                    if sym in etf_set:
                        return True
                    if ETF_SYMBOL_REGEX.search(sym):
                        return True
                    if equity_set and (sym not in equity_set):
                        return True
                    return False

                raw_df["IS_ETF"] = raw_df["SYMBOL"].apply(is_etf_or_fund)
                clean_df = raw_df[~raw_df["IS_ETF"]].copy()
                removed_count = total_raw - len(clean_df)

                clean_df["CHG_%"] = ((clean_df["CLOSE_PRICE"] - clean_df["PREV_CLOSE"]) / clean_df["PREV_CLOSE"] * 100).round(2)
                clean_df["TURNOVER_CR"] = ((clean_df["CLOSE_PRICE"] * clean_df["TTL_TRD_QNTY"]) / 1e7).round(2)
                clean_df["Chart"] = clean_df["SYMBOL"].apply(tv_link)

                # Fallback check in case EQUITY_L.csv wasn't reached
                verified_eq = len(equity_set) > 500
                return clean_df, check_date.strftime("%d-%b-%Y"), removed_count, verified_eq
        except Exception:
            continue
    return None, None, 0, False

# ---------------------------------------------------
# 2. VECTORIZED FAST MATH: RSI(9/14), WMA(21), BOLLINGER BANDS
# ---------------------------------------------------
def calc_rsi_wilder(close, length=9):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return rsi

def calc_wma_fast(series, length=21):
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) >= length:
        weights = np.arange(1, length + 1, dtype=float)
        weights = weights / weights.sum()
        windows = np.lib.stride_tricks.sliding_window_view(arr, length)
        out[length - 1 :] = windows @ weights
    return pd.Series(out, index=series.index)

def add_all_indicators(hist_df):
    out = hist_df.copy()
    close = out["Close"].squeeze()
    vol = out["Volume"].squeeze()

    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()
    out["RSI14"] = calc_rsi_wilder(close, 14)

    out["hm_rsi"] = calc_rsi_wilder(close, 9)
    out["hm_ema3"] = out["hm_rsi"].ewm(span=3, adjust=False).mean()
    out["hm_wma21"] = calc_wma_fast(out["hm_rsi"], 21)

    out["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    out["bb_upper"] = out["bb_mid"] + 2.0 * bb_std
    out["bb_lower"] = out["bb_mid"] - 2.0 * bb_std
    out["bb_width_pct"] = ((out["bb_upper"] - out["bb_lower"]) / out["bb_mid"]) * 100.0
    out["bb_width_q25"] = out["bb_width_pct"].rolling(50).quantile(0.25)

    vol_avg20 = vol.rolling(20).mean().shift(1)
    out["vol_ratio"] = vol / vol_avg20.replace(0.0, np.nan)
    return out

# ---------------------------------------------------
# 3. UPGRADED CANDLESTICK + CHART PATTERN DETECTORS
# ---------------------------------------------------
def detect_candle_pattern(hist):
    if len(hist) < 8:
        return "—"

    c = hist.iloc[-1]
    p1 = hist.iloc[-2]
    p2 = hist.iloc[-3]

    c_o, c_h, c_l, c_c = float(c["Open"]), float(c["High"]), float(c["Low"]), float(c["Close"])
    p1_o, p1_h, p1_l, p1_c = float(p1["Open"]), float(p1["High"]), float(p1["Low"]), float(p1["Close"])
    p2_o, p2_c = float(p2["Open"]), float(p2["Close"])

    rng = c_h - c_l
    if rng <= 0:
        return "—"
    body = abs(c_c - c_o)
    upper = c_h - max(c_c, c_o)
    lower = min(c_c, c_o) - c_l
    p1_body = abs(p1_c - p1_o)
    p2_body = abs(p2_c - p2_o)

    sma5 = float(hist["Close"].iloc[-6:-1].mean())
    is_downtrend = p1_c < sma5
    is_uptrend = p1_c > sma5

    # 3-Candle Reversal / Continuation
    if (
        p2_c < p2_o and p2_body > 0
        and p1_body <= 0.45 * p2_body
        and c_c > c_o and c_c >= (p2_o + p2_c) / 2.0
        and is_downtrend
    ):
        return "🟢 Morning Star"

    if (
        p2_c > p2_o and p2_body > 0
        and p1_body <= 0.45 * p2_body
        and c_c < c_o and c_c <= (p2_o + p2_c) / 2.0
        and is_uptrend
    ):
        return "🔴 Evening Star"

    if (
        (p2_c > p2_o) and (p1_c > p1_o) and (c_c > c_o)
        and (c_c > p1_c > p2_c) and (c_o >= p1_o >= p2_o)
    ):
        return "🟢 3 White Soldiers"

    if (
        (p2_c < p2_o) and (p1_c < p1_o) and (c_c < c_o)
        and (c_c < p1_c < p2_c) and (c_o <= p1_o <= p2_o)
    ):
        return "🔴 3 Black Crows"

    # 2-Candle Patterns
    if (p1_c < p1_o) and (c_c > c_o) and (c_o <= p1_c) and (c_c >= p1_o) and (body > p1_body):
        return "🟢 Bullish Engulfing"

    if (p1_c > p1_o) and (c_c < c_o) and (c_o >= p1_c) and (c_c <= p1_o) and (body > p1_body):
        return "🔴 Bearish Engulfing"

    if (
        p1_c < p1_o and c_c > c_o
        and c_o < p1_c and c_c > (p1_o + p1_c) / 2.0 and c_c < p1_o
    ):
        return "🟢 Piercing Line"

    if (
        p1_c > p1_o and c_c < c_o
        and c_o > p1_c and c_c < (p1_o + p1_c) / 2.0 and c_c > p1_o
    ):
        return "🔴 Dark Cloud Cover"

    # Single-Candle Patterns
    if body >= 0.85 * rng:
        return "🟢 Bullish Marubozu" if c_c > c_o else "🔴 Bearish Marubozu"

    if body <= 0.12 * rng:
        if lower >= 2.2 * max(upper, rng * 0.05) and upper <= 0.25 * rng:
            return "🟢 Dragonfly Doji"
        if upper >= 2.2 * max(lower, rng * 0.05) and lower <= 0.25 * rng:
            return "🔴 Gravestone Doji"
        return "🟡 Doji"

    if (lower >= 2.0 * body) and (upper <= 0.4 * body):
        return "🟢 Hammer" if is_downtrend else "🔴 Hanging Man"

    if (upper >= 2.0 * body) and (lower <= 0.4 * body):
        return "🔴 Shooting Star" if is_uptrend else "🟢 Inverted Hammer"

    if (c_h <= p1_h) and (c_l >= p1_l):
        return "🟡 Inside Bar"

    return "—"

def detect_chart_pattern(hist):
    if len(hist) < 60:
        return "—"

    closes = hist["Close"].to_numpy(dtype=float)
    highs = hist["High"].to_numpy(dtype=float)
    lows = hist["Low"].to_numpy(dtype=float)

    # Bullish: VCP
    r1 = (highs[-30:-20].max() - lows[-30:-20].min()) / max(closes[-21], 1e-6)
    r2 = (highs[-20:-10].max() - lows[-20:-10].min()) / max(closes[-11], 1e-6)
    r3 = (highs[-10:].max() - lows[-10:].min()) / max(closes[-1], 1e-6)
    if (r1 > r2 > r3) and (r3 <= 0.08) and (closes[-1] >= highs[-30:].max() * 0.94):
        return "🟢 VCP (Bullish)"

    # Bullish: Cup & Handle
    left_high = highs[-60:-40].max()
    cup_low = lows[-40:-15].min()
    right_high = highs[-15:-5].max()
    handle_low = lows[-5:].min()
    cup_depth = (left_high - cup_low) / max(left_high, 1e-6)
    if (
        0.12 <= cup_depth <= 0.35
        and abs(left_high - right_high) / max(left_high, 1e-6) <= 0.06
        and handle_low > cup_low
        and closes[-1] >= right_high * 0.95
    ):
        return "🟢 Cup & Handle"

    # Bullish: Double Bottom
    low1 = lows[-50:-25].min()
    low2 = lows[-25:-5].min()
    mid_high = highs[-35:-10].max()
    if (
        abs(low1 - low2) / max(low1, 1e-6) <= 0.035
        and (mid_high - low1) / max(low1, 1e-6) >= 0.08
        and closes[-1] >= mid_high * 0.96
    ):
        return "🟢 Double Bottom"

    # Bullish: Ascending Triangle
    res_high = highs[-30:].max()
    near_res_count = np.sum(highs[-30:] >= res_high * 0.985)
    low_first = lows[-30:-15].min()
    low_second = lows[-15:].min()
    if (near_res_count >= 2) and (low_second > low_first * 1.03) and (closes[-1] >= res_high * 0.95):
        return "🟢 Ascending Triangle"

    # Bearish: Double Top
    high1 = highs[-50:-25].max()
    high2 = highs[-25:-5].max()
    mid_low = lows[-35:-10].min()
    if (
        abs(high1 - high2) / max(high1, 1e-6) <= 0.035
        and (high1 - mid_low) / max(high1, 1e-6) >= 0.08
        and closes[-1] <= mid_low * 1.04
    ):
        return "🔴 Double Top"

    # Bearish: Descending Triangle
    sup_low = lows[-30:].min()
    near_sup_count = np.sum(lows[-30:] <= sup_low * 1.015)
    high_first = highs[-30:-15].max()
    high_second = highs[-15:].max()
    if (near_sup_count >= 2) and (high_second < high_first * 0.97) and (closes[-1] <= sup_low * 1.05):
        return "🔴 Descending Triangle"

    return "—"

# ---------------------------------------------------
# 4. FAST BATCHED YFINANCE DOWNLOADER (SHARED CACHE)
# ---------------------------------------------------
def extract_ticker_df(raw, ticker):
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
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in sub.columns for col in needed):
        return pd.DataFrame()
    sub = sub[needed].apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close"])
    sub = sub[~sub.index.duplicated(keep="last")].sort_index()
    return sub

@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_yf_batch_cached(batch_tuple, period, interval):
    out = {}
    yf_tickers = [f"{s}.NS" if not s.endswith((".NS", ".BO")) else s for s in batch_tuple]
    try:
        raw = yf.download(
            tickers=yf_tickers,
            period=period,
            interval=interval,
            group_by="ticker",
            auto_adjust=False,
            threads=True,
            progress=False,
        )
        min_bars = 40 if interval == "1wk" else 65
        for t in yf_tickers:
            t_df = extract_ticker_df(raw, t)
            if not t_df.empty and len(t_df) >= min_bars:
                out[t.replace(".NS", "")] = t_df
    except Exception:
        pass
    return out

def download_universe_history(symbols, period="1y", interval="1d", batch_size=50, label="NSE stocks"):
    data_map = {}
    unique_syms = list(dict.fromkeys([s.strip().upper() for s in symbols if s and str(s).strip()]))
    if not unique_syms:
        return data_map
    total_batches = int(np.ceil(len(unique_syms) / batch_size))
    prog = st.progress(0.0, text=f"{label} ({len(unique_syms)} stocks) data load ho raha hai...")
    for i in range(total_batches):
        batch = tuple(unique_syms[i * batch_size : (i + 1) * batch_size])
        data_map.update(_fetch_yf_batch_cached(batch, period, interval))
        prog.progress((i + 1) / total_batches, text=f"{label}: Batch {i + 1}/{total_batches} complete...")
        if total_batches > 3 and i < total_batches - 1:
            time.sleep(0.15)
    prog.empty()
    return data_map

# ---------------------------------------------------
# 5. UNIFIED TECHNICAL SNAPSHOT (MAIN BOARD + DEEP PATTERNS)
# ---------------------------------------------------
def build_technical_snapshot(data_map, bhav_lookup, sector_map):
    rows = []
    for sym, raw_df in data_map.items():
        try:
            df_i = add_all_indicators(raw_df)
            req_cols = ["EMA20", "EMA50", "hm_rsi", "hm_ema3", "hm_wma21", "bb_mid"]
            if len(df_i) < 60 or df_i[req_cols].iloc[-2:].isna().any().any():
                continue

            c = df_i.iloc[-1]
            p = df_i.iloc[-2]
            close = float(c["Close"])
            prev_close = float(p["Close"])
            if close <= 0 or prev_close <= 0:
                continue

            b = bhav_lookup.get(sym, {})
            chg_pct = float(b.get("CHG_%", ((close - prev_close) / prev_close) * 100.0))
            deliv_pct = float(b.get("DELIV_PER")) if b.get("DELIV_PER") is not None else np.nan
            turn_cr = float(b.get("TURNOVER_CR")) if b.get("TURNOVER_CR") is not None else np.nan

            ema20, ema50 = float(c["EMA20"]), float(c["EMA50"])
            p_ema20, p_ema50 = float(p["EMA20"]), float(p["EMA50"])
            rsi9, ema3, wma21 = float(c["hm_rsi"]), float(c["hm_ema3"]), float(c["hm_wma21"])
            rsi14 = float(c["RSI14"]) if pd.notna(c["RSI14"]) else np.nan
            bb_mid = float(c["bb_mid"])
            vol_x = float(c["vol_ratio"]) if pd.notna(c["vol_ratio"]) else 1.0

            # EMA 20/50 Status
            if (p_ema20 <= p_ema50) and (ema20 > ema50):
                ema_status = "🟢 Bullish Cross (20>50)"
            elif (p_ema20 >= p_ema50) and (ema20 < ema50):
                ema_status = "🔴 Bearish Cross (20<50)"
            elif close > ema20 > ema50:
                ema_status = "🟢 Bullish (Above 20/50)"
            elif close < ema20 < ema50:
                ema_status = "🔴 Bearish (Below 20/50)"
            else:
                ema_status = "🟡 Sideways"

            # Hilega Milega Quick Signal
            if rsi9 >= 85 and wma21 > rsi9:
                hm_sig = "🟡 Top Warning"
            elif rsi9 <= 15 and wma21 < rsi9:
                hm_sig = "🟡 Bottom Warning"
            elif rsi9 > 50 and ema3 > 50 and wma21 > 50 and rsi9 > ema3 > wma21:
                hm_sig = "🟢 Strong Momentum"
            elif rsi9 > 50 and ema3 > 50 and close > bb_mid:
                hm_sig = "🟢 HM Bullish"
            elif rsi9 < 50 and ema3 < 50 and wma21 < 50 and rsi9 < ema3 < wma21:
                hm_sig = "🔴 Strong Bearish"
            elif rsi9 < 50 and ema3 < 50 and close < bb_mid:
                hm_sig = "🔴 HM Bearish"
            else:
                hm_sig = "🟡 Sideways/Wait"

            # Entry Setup
            high_20 = float(df_i["High"].iloc[-21:-1].max())
            low_20 = float(df_i["Low"].iloc[-21:-1].min())
            dist_from_high = ((high_20 - close) / max(high_20, 1e-6)) * 100.0
            last_5_range = ((df_i["High"].iloc[-5:].max() - df_i["Low"].iloc[-5:].min()) / close) * 100.0

            if (close > high_20) and (vol_x >= 1.5):
                setup = "🟢 Fresh Breakout + Vol"
            elif (close > ema20 > ema50) and (0 <= dist_from_high <= 4.5) and (last_5_range <= 7.5):
                setup = "🟢 Pre-Breakout Entry"
            elif (close > ema50) and (abs(close - ema20) / max(ema20, 1e-6) <= 0.018):
                setup = "🟢 20 EMA Support"
            elif close < low_20:
                setup = "🔴 Breakdown (Bearish)"
            else:
                setup = "—"

            candle = detect_candle_pattern(df_i)
            chart_pat = detect_chart_pattern(df_i)

            # Transparent Momentum Score (0 - 100)
            mom_score = 0
            if close > ema20 > ema50:
                mom_score += 25
            elif close > ema20:
                mom_score += 10
            if rsi9 > 50 and ema3 > 50:
                mom_score += 15
            if wma21 > 50 and rsi9 > ema3 > wma21:
                mom_score += 15
            if chg_pct > 0:
                mom_score += min(15, int(round(chg_pct * 3.5 + 2)))
            if vol_x >= 1.5:
                mom_score += 15
            elif vol_x >= 1.2:
                mom_score += 8
            if pd.notna(deliv_pct):
                if deliv_pct >= 50:
                    mom_score += 10
                elif deliv_pct >= 40:
                    mom_score += 5
            if dist_from_high <= 3.0 and chg_pct > 0:
                mom_score += 5
            mom_score = min(100, mom_score)

            rows.append({
                "SYMBOL": sym,
                "Sector": sector_map.get(sym, "Other"),
                "Price (₹)": round(close, 2),
                "Chg %": round(chg_pct, 2),
                "Deliv %": round(deliv_pct, 1) if pd.notna(deliv_pct) else np.nan,
                "Turn (₹ Cr)": round(turn_cr, 1) if pd.notna(turn_cr) else np.nan,
                "Mom Score": mom_score,
                "EMA 20/50": ema_status,
                "HM Signal": hm_sig,
                "Entry Setup": setup,
                "Chart Pattern": chart_pat,
                "Candle Pattern": candle,
                "Vol x": round(vol_x, 2),
                "RSI(9)": round(rsi9, 1),
                "RSI(14)": round(rsi14, 1) if pd.notna(rsi14) else np.nan,
                "Chart": tv_link(sym),
            })
        except Exception:
            continue

    snap_df = pd.DataFrame(rows)
    if not snap_df.empty:
        snap_df = snap_df.sort_values(["Mom Score", "Chg %"], ascending=[False, False]).reset_index(drop=True)
    return snap_df

# ---------------------------------------------------
# 6. SECTOR STRENGTH BOARD (NIFTY 500 + BHAVCOPY)
# ---------------------------------------------------
def compute_sector_board(bhav_df, n500_syms, sector_map):
    if not n500_syms:
        return pd.DataFrame()
    sdf = bhav_df[bhav_df["SYMBOL"].isin(n500_syms)].copy()
    if sdf.empty:
        return pd.DataFrame()
    sdf["Sector"] = sdf["SYMBOL"].map(sector_map).fillna("Other")

    agg_rows = []
    for sec, grp in sdf.groupby("Sector"):
        if sec == "Other" or len(grp) < 3:
            continue
        gainers = int((grp["CHG_%"] > 0).sum())
        losers = int((grp["CHG_%"] < 0).sum())
        total = len(grp)
        breadth = (gainers / total) * 100.0
        avg_chg = float(grp["CHG_%"].mean())
        avg_deliv = float(grp["DELIV_PER"].mean())
        turn_cr = float(grp["TURNOVER_CR"].sum())

        best = grp.sort_values("CHG_%", ascending=False).iloc[0]
        top_mover = f"{best['SYMBOL']} ({best['CHG_%']:+.1f}%)"

        if avg_chg >= 1.0 and breadth >= 65:
            status = "🟢 Strong Bullish"
        elif avg_chg > 0.2 and breadth >= 52:
            status = "🟢 Bullish"
        elif avg_chg <= -1.0 and breadth <= 35:
            status = "🔴 Strong Bearish"
        elif avg_chg < -0.2 and breadth <= 48:
            status = "🔴 Bearish"
        else:
            status = "🟡 Mixed / Sideways"

        agg_rows.append({
            "Sector": sec,
            "Status": status,
            "Avg Chg %": round(avg_chg, 2),
            "Breadth %": round(breadth, 1),
            "Adv / Dec": f"{gainers} / {losers}",
            "Avg Deliv %": round(avg_deliv, 1),
            "Turnover (₹ Cr)": round(turn_cr, 0),
            "Top Stock": top_mover,
            "Stocks": total,
        })

    sec_df = pd.DataFrame(agg_rows)
    if not sec_df.empty:
        sec_df = sec_df.sort_values(["Avg Chg %", "Breadth %"], ascending=[False, False]).reset_index(drop=True)
    return sec_df

# ---------------------------------------------------
# 7. HILEGA MILEGA + BOLLINGER BANDS SCANNER
# ---------------------------------------------------
def run_hm_scans(
    data_map, sector_map, direction, avoid_squeeze, min_bb_width,
    min_mom_gap, adv_lookback, fresh_window, capital, risk_pct
):
    fresh_rows, mom_rows, adv_rows, exit_rows = [], [], [], []
    ind_cache = {}
    is_bull = direction == "Bullish (Long)"
    max_risk_amt = capital * (risk_pct / 100.0)

    for sym, raw_df in data_map.items():
        try:
            hm_df = add_all_indicators(raw_df)
            check_cols = ["hm_rsi", "hm_ema3", "hm_wma21", "bb_mid", "bb_width_q25"]
            if len(hm_df) < max(60, adv_lookback + 25) or hm_df[check_cols].iloc[-4:].isna().any().any():
                continue

            ind_cache[sym] = hm_df.tail(150).copy()
            c, p1, p2 = hm_df.iloc[-1], hm_df.iloc[-2], hm_df.iloc[-3]

            close, opn, low, high = float(c["Close"]), float(c["Open"]), float(c["Low"]), float(c["High"])
            prev_close = float(p1["Close"])
            chg_pct = ((close - prev_close) / prev_close * 100.0) if prev_close else 0.0

            rsi, ema3, wma21 = float(c["hm_rsi"]), float(c["hm_ema3"]), float(c["hm_wma21"])
            bb_mid, bb_upper, bb_lower = float(c["bb_mid"]), float(c["bb_upper"]), float(c["bb_lower"])
            bb_w, bb_q25 = float(c["bb_width_pct"]), float(c["bb_width_q25"])
            vol_ratio = float(c["vol_ratio"]) if pd.notna(c["vol_ratio"]) else 1.0

            is_squeeze = (bb_w < bb_q25) or (bb_w < min_bb_width)
            pass_squeeze = (not avoid_squeeze) or (not is_squeeze)
            candle_pat = detect_candle_pattern(hm_df)

            def sizing(sl_price):
                dist = (close - sl_price) if is_bull else (sl_price - close)
                if dist <= 0:
                    return 0.0, 0
                return round(dist, 2), int(max_risk_amt // dist)

            base = {
                "SYMBOL": sym,
                "Sector": sector_map.get(sym, "Other"),
                "LTP (₹)": round(close, 2),
                "Chg %": round(chg_pct, 2),
                "RSI(9)": round(rsi, 1),
                "EMA(3)": round(ema3, 1),
                "WMA(21)": round(wma21, 1),
                "20 SMA (₹)": round(bb_mid, 2),
                "BB W%": round(bb_w, 2),
                "Vol x": round(vol_ratio, 2),
                "Candle Pattern": candle_pat,
                "Chart": tv_link(sym),
            }

            if is_bull:
                sl_val = round(min(bb_mid, low), 2) if close > bb_mid else round(low, 2)
                risk_sh, qty = sizing(sl_val)
                tgt_1_2 = round(close + 2 * risk_sh, 2) if risk_sh > 0 else round(bb_upper, 2)

                prev_slice = hm_df.iloc[-(fresh_window + 1) : -1]
                recently_below = (prev_slice["hm_rsi"] <= 50.0).any() or (prev_slice["hm_ema3"] <= 50.0).any()
                if (
                    pass_squeeze and rsi > 50.0 and ema3 > 50.0 and recently_below
                    and close > bb_mid and close > opn and rsi < 78.0
                ):
                    status = "🟢 Fresh + Add-On (WMA>50)" if wma21 > 50.0 else "🟢 Fresh Entry (Wait WMA>50)"
                    fresh_rows.append({
                        **base, "Setup": status, "SL (₹)": sl_val,
                        "1:2 Target (₹)": tgt_1_2, "BB Upper (₹)": round(bb_upper, 2), "Qty": qty
                    })

                gap = rsi - wma21
                if (
                    pass_squeeze and rsi > 50.0 and ema3 > 50.0 and wma21 > 50.0
                    and rsi > ema3 > wma21 and gap >= min_mom_gap and close > bb_mid
                ):
                    _, qty_mom = sizing(bb_mid)
                    mom_rows.append({
                        **base, "Spread": round(gap, 1), "SL (20 SMA)": round(bb_mid, 2),
                        "BB Upper (₹)": round(bb_upper, 2), "Qty": qty_mom
                    })

                pb_full = hm_df.iloc[-(adv_lookback + 1) :]
                pb_prev = hm_df.iloc[-(adv_lookback + 1) : -1]
                wma_held_50 = float(pb_full["hm_wma21"].min()) >= 50.0
                rsi_dipped = (pb_prev["hm_rsi"] < 50.0).any()
                cross_back = (rsi > wma21) and (
                    float(p1["hm_rsi"]) <= float(p1["hm_wma21"]) or float(p2["hm_rsi"]) <= float(p2["hm_wma21"])
                )
                if pass_squeeze and wma_held_50 and rsi_dipped and cross_back and close > opn:
                    prev_high = float(hm_df["High"].iloc[-25:-1].max())
                    upside_pct = ((prev_high - close) / close) * 100.0
                    adv_rows.append({
                        **base, "Prev High (₹)": round(prev_high, 2),
                        "Upside %": round(upside_pct, 2), "SL (₹)": sl_val, "Qty": qty
                    })

                if (rsi >= 85.0) and (wma21 > rsi):
                    exit_rows.append({**base, "Alert": "🟡 Top Warning (Book Partial)"})
                elif close < bb_mid and rsi < 50.0 and (prev_close >= float(p1["bb_mid"]) or float(p1["hm_rsi"]) >= 50.0):
                    exit_rows.append({**base, "Alert": "🔴 Full Exit (Below 20 SMA & 50)"})
            else:
                sl_val = round(max(bb_mid, high), 2) if close < bb_mid else round(high, 2)
                risk_sh, qty = sizing(sl_val)
                tgt_1_2 = round(close - 2 * risk_sh, 2) if risk_sh > 0 else round(bb_lower, 2)

                prev_slice = hm_df.iloc[-(fresh_window + 1) : -1]
                recently_above = (prev_slice["hm_rsi"] >= 50.0).any() or (prev_slice["hm_ema3"] >= 50.0).any()
                if (
                    pass_squeeze and rsi < 50.0 and ema3 < 50.0 and recently_above
                    and close < bb_mid and close < opn and rsi > 22.0
                ):
                    status = "🔴 Fresh Short + Add (WMA<50)" if wma21 < 50.0 else "🔴 Fresh Short (Wait WMA<50)"
                    fresh_rows.append({
                        **base, "Setup": status, "SL (₹)": sl_val,
                        "1:2 Target (₹)": tgt_1_2, "BB Lower (₹)": round(bb_lower, 2), "Qty": qty
                    })

                gap = wma21 - rsi
                if (
                    pass_squeeze and rsi < 50.0 and ema3 < 50.0 and wma21 < 50.0
                    and rsi < ema3 < wma21 and gap >= min_mom_gap and close < bb_mid
                ):
                    _, qty_mom = sizing(bb_mid)
                    mom_rows.append({
                        **base, "Spread": round(gap, 1), "SL (20 SMA)": round(bb_mid, 2),
                        "BB Lower (₹)": round(bb_lower, 2), "Qty": qty_mom
                    })

                pb_full = hm_df.iloc[-(adv_lookback + 1) :]
                pb_prev = hm_df.iloc[-(adv_lookback + 1) : -1]
                wma_held_50 = float(pb_full["hm_wma21"].max()) <= 50.0
                rsi_spiked = (pb_prev["hm_rsi"] > 50.0).any()
                cross_down = (rsi < wma21) and (
                    float(p1["hm_rsi"]) >= float(p1["hm_wma21"]) or float(p2["hm_rsi"]) >= float(p2["hm_wma21"])
                )
                if pass_squeeze and wma_held_50 and rsi_spiked and cross_down and close < opn:
                    prev_low = float(hm_df["Low"].iloc[-25:-1].min())
                    down_pct = ((close - prev_low) / close) * 100.0
                    adv_rows.append({
                        **base, "Prev Low (₹)": round(prev_low, 2),
                        "Down %": round(down_pct, 2), "SL (₹)": sl_val, "Qty": qty
                    })

                if (rsi <= 15.0) and (wma21 < rsi):
                    exit_rows.append({**base, "Alert": "🟡 Bottom Warning (Book Short)"})
                elif close > bb_mid and rsi > 50.0 and (prev_close <= float(p1["bb_mid"]) or float(p1["hm_rsi"]) <= 50.0):
                    exit_rows.append({**base, "Alert": "🔴 Cover Exit (Above 20 SMA & 50)"})
        except Exception:
            continue

    fresh_df, mom_df, adv_df, exit_df = pd.DataFrame(fresh_rows), pd.DataFrame(mom_rows), pd.DataFrame(adv_rows), pd.DataFrame(exit_rows)
    if not fresh_df.empty:
        fresh_df = fresh_df.sort_values("Vol x", ascending=False).reset_index(drop=True)
    if not mom_df.empty:
        mom_df = mom_df.sort_values("Spread", ascending=False).reset_index(drop=True)
    if not adv_df.empty:
        sort_col = "Upside %" if is_bull else "Down %"
        adv_df = adv_df.sort_values(sort_col, ascending=False).reset_index(drop=True)
    if not exit_df.empty:
        exit_df = exit_df.sort_values("Alert").reset_index(drop=True)
    return fresh_df, mom_df, adv_df, exit_df, ind_cache

def plot_hm_bb(sub_df, symbol, interval, bars=80):
    sub = sub_df.tail(bars).copy()
    x_fmt = "%d-%b %H:%M" if interval == "1h" else "%d-%b-%y"
    x_labels = sub.index.strftime(x_fmt).tolist()

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.6, 0.4],
        subplot_titles=(f"{symbol} ({interval}) — Bollinger Bands (20, 2)", "Hilega Milega (RSI 9 | 3 EMA | 21 WMA)"),
    )
    fig.add_trace(go.Scatter(x=x_labels, y=sub["bb_upper"], line=dict(color="rgba(148,163,184,0.6)", width=1), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=sub["bb_lower"], line=dict(color="rgba(148,163,184,0.6)", width=1), fill="tonexty", fillcolor="rgba(148,163,184,0.12)", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=sub["bb_mid"], line=dict(color="#f59e0b", width=1.6), name="20 SMA"), row=1, col=1)
    fig.add_trace(go.Candlestick(x=x_labels, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"], name="Price", increasing_line_color="#22c55e", decreasing_line_color="#ef4444"), row=1, col=1)

    rsi_vals = sub["hm_rsi"].to_numpy()
    mid_50 = np.full(len(x_labels), 50.0)
    fig.add_trace(go.Scatter(x=x_labels, y=mid_50, line=dict(width=0), hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=np.where(rsi_vals >= 50, rsi_vals, 50.0), line=dict(width=0), fill="tonexty", fillcolor="rgba(236,72,153,0.22)", hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=mid_50, line=dict(width=0), hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=np.where(rsi_vals < 50, rsi_vals, 50.0), line=dict(width=0), fill="tonexty", fillcolor="rgba(59,130,246,0.22)", hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=mid_50, line=dict(color="#94a3b8", width=1, dash="dash"), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=sub["hm_rsi"], line=dict(color="#f1f5f9", width=1.8), name="RSI 9"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=sub["hm_ema3"], line=dict(color="#22c55e", width=1.6), name="3 EMA"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=sub["hm_wma21"], line=dict(color="#ef4444", width=1.8), name="21 WMA"), row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=580,
        margin=dict(l=10, r=10, t=40, b=15),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )
    fig.update_xaxes(type="category", nticks=10)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig

def plot_sector_bar(sec_df):
    sdf = sec_df.sort_values("Avg Chg %", ascending=True).copy()
    colors = ["#22c55e" if v >= 0 else "#ef4444" for v in sdf["Avg Chg %"]]
    fig = go.Figure(
        go.Bar(
            x=sdf["Avg Chg %"],
            y=sdf["Sector"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in sdf["Avg Chg %"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=max(320, len(sdf) * 26),
        margin=dict(l=10, r=40, t=25, b=15),
        xaxis_title="Avg Sector Change (%)",
        yaxis_title="",
    )
    return fig

# ---------------------------------------------------
# 8. PARALLEL FUNDAMENTALS FETCHER (₹ CRORES)
# ---------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_single_fundamental(symbol):
    try:
        info = yf.Ticker(f"{symbol}.NS").info or {}
        mcap = info.get("marketCap")
        mcap_cr = round(mcap / 1e7, 0) if mcap else None
        roe = info.get("returnOnEquity")
        dte = info.get("debtToEquity")
        rev_g = info.get("revenueGrowth")
        pe = info.get("trailingPE")

        score = 0
        if roe is not None and roe >= 0.15:
            score += 1
        if dte is not None and dte <= 80:
            score += 1
        if rev_g is not None and rev_g >= 0.10:
            score += 1
        if pe is not None and 0 < pe <= 45:
            score += 1

        if score >= 3:
            fund_tag = "🟢 Strong"
        elif score == 2:
            fund_tag = "🟡 Average"
        else:
            fund_tag = "🔴 Weak"

        return {
            "SYMBOL": symbol,
            "MCap (₹ Cr)": float(mcap_cr) if mcap_cr is not None else np.nan,
            "Fundamentals": fund_tag,
            "ROE %": round(roe * 100, 1) if roe is not None else np.nan,
            "D/E": round(dte / 100, 2) if dte is not None else np.nan,
            "PE": round(pe, 1) if pe is not None else np.nan,
            "Sales Gr %": round(rev_g * 100, 1) if rev_g is not None else np.nan,
            "Score": score,
        }
    except Exception:
        return None

def fetch_fundamentals_parallel(symbols, max_workers=8):
    results = []
    prog = st.progress(0.0, text=f"Fundamentals load ho rahe hain ({len(symbols)} stocks)...")
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_single_fundamental, s): s for s in symbols}
        for fut in as_completed(futures):
            r = fut.result()
            if r:
                results.append(r)
            done += 1
            prog.progress(done / max(len(symbols), 1), text=f"Fundamentals: {done}/{len(symbols)} complete...")
    prog.empty()
    return pd.DataFrame(results)

# ---------------------------------------------------
# 9. AUTO-UPDATED LIVE NEWS (NO STOCK TYPING NEEDED!)
# ---------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def fetch_rss_feed(query, lang="hi", limit=15):
    q = urllib.parse.quote(query)
    if lang == "hi":
        url = f"https://news.google.com/rss/search?q={q}&hl=hi&gl=IN&ceid=IN:hi"
    else:
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"

    items = []
    try:
        res = requests.get(url, headers=RSS_HEADERS, timeout=10)
        res.raise_for_status()
        root = ET.fromstring(res.content)
        for item in root.findall(".//item")[:limit]:
            raw_title = (item.find("title").text or "").strip()
            link = (item.find("link").text or "").strip()
            pub_raw = item.find("pubDate").text if item.find("pubDate") is not None else ""
            source = ""
            title = raw_title
            if " - " in raw_title:
                parts = raw_title.rsplit(" - ", 1)
                title, source = parts[0].strip(), parts[1].strip()
            try:
                dt = parsedate_to_datetime(pub_raw).astimezone(IST)
                ts_val = dt.timestamp()
                date_str = dt.strftime("%d %b, %I:%M %p IST")
            except Exception:
                ts_val = 0.0
                date_str = pub_raw[:16]
            if title and link:
                items.append({
                    "title": title,
                    "source": source,
                    "link": link,
                    "date": date_str,
                    "ts": ts_val,
                })
    except Exception:
        pass
    return items

@st.cache_data(ttl=900, show_spinner=False)
def fetch_auto_market_news():
    feeds = {
        "Buzzing Stocks (Hindi)": ("शेयर बाजार आज ताजा खबर OR चर्चित शेयर NSE BSE", "hi", 18),
        "Results, Orders & Deals (Hindi)": ("कंपनी तिमाही नतीजे OR नया ऑर्डर OR ब्लॉक डील शेयर", "hi", 15),
        "Guidance & Order Book (EN)": ('when:2d (NSE OR BSE) ("order win" OR "management guidance" OR "quarterly results" OR "block deal")', "en", 15),
        "IPO News (Hindi)": ("IPO न्यूज GMP अलॉटमेंट लिस्टिंग आज", "hi", 12),
    }
    seen_titles = set()
    categorized = {}
    all_items = []

    for cat, (q, lang, lim) in feeds.items():
        rows = fetch_rss_feed(q, lang=lang, limit=lim)
        rows.sort(key=lambda x: x["ts"], reverse=True)
        unique_cat = []
        for r in rows:
            norm = re.sub(r"\W+", "", r["title"].lower())[:60]
            if norm not in seen_titles:
                seen_titles.add(norm)
                unique_cat.append({**r, "category": cat})
                all_items.append({**r, "category": cat})
        categorized[cat] = unique_cat

    all_items.sort(key=lambda x: x["ts"], reverse=True)
    return categorized, all_items

# ---------------------------------------------------
# 10. IPO GMP SCRAPER
# ---------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_ipo_gmp_table(url):
    try:
        res = requests.get(url, headers=RSS_HEADERS, timeout=12)
        if res.status_code == 200:
            tables = pd.read_html(io.StringIO(res.text))
            if tables:
                tables.sort(key=lambda t: len(t), reverse=True)
                return tables[0]
    except Exception:
        return None
    return None

# ---------------------------------------------------
# MAIN APP HEADER & BASE DATA LOAD
# ---------------------------------------------------
st.title("📈 My Personal NSE Pro Scanner")
st.caption("Main Board Momentum & Sectors • Zero-ETF Delivery • Full Nifty 500 Patterns & Candles • Hilega Milega + BB • Auto Live News")

with st.spinner("NSE Bhavcopy, Equity/ETF Filter aur Nifty 500 Sector data load ho raha hai..."):
    bhav_df, data_date, etfs_removed, eq_verified = fetch_latest_nse_bhavcopy()
    n500_syms, sector_map, name_map = fetch_nifty_index_with_sector("ind_nifty500list.csv")

if bhav_df is None or bhav_df.empty:
    st.error("NSE server se data fetch nahi ho paaya. Thodi der baad refresh karein.")
    st.stop()

if not n500_syms:
    # Graceful fallback to Top 500 active pure equity stocks from Bhavcopy
    n500_syms = bhav_df.sort_values("TURNOVER_CR", ascending=False)["SYMBOL"].head(500).tolist()
    st.warning("Nifty 500 CSV temporarily unreachable tha; Bhavcopy ke Top 500 active pure equity stocks use kiye gaye hain.")

bhav_lookup = bhav_df.set_index("SYMBOL")[["CHG_%", "DELIV_PER", "TURNOVER_CR", "CLOSE_PRICE"]].to_dict("index")
sec_board = compute_sector_board(bhav_df, n500_syms, sector_map)

# Status Bar
filter_note = "Official EQUITY_L + ETF List Verified" if eq_verified else "ETF Regex Filter Active"
st.success(
    f"Data Date: **{data_date}** | Pure Equities: **{len(bhav_df)}** | "
    f"ETFs/Liquid Funds Hataye: **{etfs_removed}** ({filter_note}) | "
    f"Nifty 500 Loaded: **{len(n500_syms)}**"
)

# Shared Full Nifty 500 history + snapshot (computed once, cached 30 min across all tabs)
n500_hist = download_universe_history(n500_syms, period="1y", interval="1d", batch_size=50, label="Nifty 500")
n500_snap = build_technical_snapshot(n500_hist, bhav_lookup, sector_map)
news_by_cat, all_latest_news = fetch_auto_market_news()

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🏠 Main Board",
    "🔥 Delivery & Gainers",
    "🎯 Deep Patterns (500)",
    "⚡ Hilega Milega + BB",
    "💎 Fundamentals",
    "📰 Auto Live News",
    "📢 IPO GMP",
])

# ===================================================
# TAB 1: MAIN BOARD (SECTORS + MOMENTUM + CANDLES + NEWS PREVIEW)
# ===================================================
with tab1:
    n500_bhav = bhav_df[bhav_df["SYMBOL"].isin(n500_syms)]
    adv_cnt = int((n500_bhav["CHG_%"] > 0).sum())
    dec_cnt = int((n500_bhav["CHG_%"] < 0).sum())
    top_sec_txt = f"{sec_board.iloc[0]['Sector']} ({sec_board.iloc[0]['Avg Chg %']:+.2f}%)" if not sec_board.empty else "—"
    bull_mom_cnt = int(((n500_snap["Mom Score"] >= 65) & (n500_snap["Chg %"] > 0)).sum()) if not n500_snap.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Nifty 500 Adv / Dec", f"{adv_cnt} / {dec_cnt}")
    k2.metric("Strong Momentum (Score≥65)", bull_mom_cnt)
    k3.metric("Top Bullish Sector", top_sec_txt)
    k4.metric("ETFs Blocked (Clean Data)", etfs_removed)

    st.subheader("🧭 Kaunsa Sector Bullish / Bearish Hai? (Nifty 500 Breadth)")
    if not sec_board.empty:
        col_s1, col_s2 = st.columns([1.35, 1.0]) if PLOTLY_AVAILABLE else (st.container(), None)
        with col_s1:
            st.dataframe(
                style_clean_table(
                    sec_board[["Sector", "Status", "Avg Chg %", "Breadth %", "Adv / Dec", "Avg Deliv %", "Turnover (₹ Cr)", "Top Stock", "Stocks"]],
                    badge_cols=["Status"],
                    signed_cols=["Avg Chg %"],
                    fmt_map=COMMON_FMT,
                ),
                hide_index=True,
                **FULL_W,
            )
        if PLOTLY_AVAILABLE and col_s2 is not None:
            with col_s2:
                st.plotly_chart(plot_sector_bar(sec_board), **FULL_W)
    else:
        st.info("Sector CSV unavailable होने ki wajah se sector breakdown nahi dikh paya.")

    st.divider()
    st.subheader("🚀 Aaj ke Top Momentum Stocks (Candle + Chart Pattern + HM + EMA)")

    mb_c1, mb_c2, mb_c3 = st.columns(3)
    with mb_c1:
        mb_mode = st.radio(
            "Filter:",
            ["🟢 Bullish Momentum", "🕯️ Candle Pattern + Momentum", "🔴 Bearish Weakness"],
            horizontal=False,
        )
    with mb_c2:
        sec_options = ["Sabhi Sectors (All)"] + sorted(sec_board["Sector"].tolist() if not sec_board.empty else [])
        mb_sec = st.selectbox("Sector Filter (Optional):", sec_options)
    with mb_c3:
        mb_limit = st.slider("Kitne stocks dikhayein?", 20, 150, 50, step=10)

    if not n500_snap.empty:
        view_mb = n500_snap.copy()
        if mb_sec != "Sabhi Sectors (All)":
            view_mb = view_mb[view_mb["Sector"] == mb_sec]

        if mb_mode == "🟢 Bullish Momentum":
            view_mb = view_mb[view_mb["Chg %"] > 0].sort_values(["Mom Score", "Chg %"], ascending=[False, False])
        elif mb_mode == "🕯️ Candle Pattern + Momentum":
            view_mb = view_mb[(view_mb["Candle Pattern"] != "—") & (view_mb["Chg %"] > 0)].sort_values(["Mom Score", "Chg %"], ascending=[False, False])
        else:
            view_mb = view_mb[view_mb["Chg %"] < 0].sort_values(["Mom Score", "Chg %"], ascending=[True, True])

        mb_cols = [
            "SYMBOL", "Sector", "Price (₹)", "Chg %", "Deliv %", "Turn (₹ Cr)",
            "Mom Score", "EMA 20/50", "HM Signal", "Candle Pattern", "Chart Pattern",
            "Entry Setup", "Vol x", "RSI(9)", "Chart"
        ]
        st.caption(f"Total matches: **{len(view_mb)}** stocks (showing top {min(mb_limit, len(view_mb))})")
        st.dataframe(
            style_clean_table(
                view_mb[mb_cols].head(mb_limit),
                badge_cols=["EMA 20/50", "HM Signal", "Candle Pattern", "Chart Pattern", "Entry Setup"],
                signed_cols=["Chg %"],
                rsi_cols=["RSI(9)"],
                fmt_map=COMMON_FMT,
            ),
            column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
            hide_index=True,
            **FULL_W,
        )
    else:
        st.warning("Yahoo Finance se Nifty 500 momentum data abhi load nahi hua. Page refresh karke try karein.")

    st.divider()
    st.subheader("📰 Latest Market Headlines (Auto-Updated)")
    if all_latest_news:
        for n in all_latest_news[:6]:
            src_txt = f" • {n['source']}" if n["source"] else ""
            st.markdown(
                f"- **[{n['title']}]({n['link']})**  \n  <small>{n['category']} | {n['date']}{src_txt}</small>",
                unsafe_allow_html=True,
            )
        st.caption("Poori stock market, results, order wins aur IPO news dekhne ke liye **`📰 Auto Live News`** tab kholein.")
    else:
        st.info("News feed abhi reach nahi ho payi. **`📰 Auto Live News`** tab mein Refresh dabayein.")

# ===================================================
# TAB 2: DELIVERY & GAINERS / LOSERS (100% ETF-FREE)
# ===================================================
with tab2:
    st.subheader("🔥 Pure Equity Delivery, Gainers & Losers (Zero ETFs)")
    d_c1, d_c2 = st.columns([1.4, 1.0])
    with d_c1:
        view_type = st.radio("View chunein:", ["High Delivery + ₹ Cr", "Top 50 Gainers", "Top 50 Losers"], horizontal=True)
    with d_c2:
        deliv_univ = st.radio("Stock List:", ["All Pure Equities", "Sirf Nifty 500"], horizontal=True)

    base_d = bhav_df.copy()
    if deliv_univ == "Sirf Nifty 500":
        base_d = base_d[base_d["SYMBOL"].isin(n500_syms)].copy()
    base_d["Sector"] = base_d["SYMBOL"].map(sector_map).fillna("—")

    if view_type == "High Delivery + ₹ Cr":
        c1, c2, c3 = st.columns(3)
        with c1:
            min_price = st.number_input("Min Price (₹)", value=50, step=10)
        with c2:
            min_deliv = st.slider("Min Delivery %", 30, 95, 50)
        with c3:
            min_turn_cr = st.number_input("Min Turnover (₹ Cr)", value=10, step=5)

        only_green = st.checkbox("Sirf Green (Positive %) stocks dikhayein", value=True)
        filtered = base_d[
            (base_d["CLOSE_PRICE"] >= min_price)
            & (base_d["DELIV_PER"] >= min_deliv)
            & (base_d["TURNOVER_CR"] >= min_turn_cr)
        ]
        if only_green:
            filtered = filtered[filtered["CHG_%"] > 0]
        filtered = filtered.sort_values(by=["DELIV_PER", "TURNOVER_CR"], ascending=[False, False])
        show_df = filtered
    elif view_type == "Top 50 Gainers":
        show_df = base_d[base_d["TURNOVER_CR"] >= 5].sort_values(by="CHG_%", ascending=False).head(50)
        filtered = show_df
    else:
        show_df = base_d[base_d["TURNOVER_CR"] >= 5].sort_values(by="CHG_%", ascending=True).head(50)
        filtered = show_df

    st.caption(f"Total Pure Equity Stocks Found: **{len(show_df)}** (ETFs/Liquid Funds removed)")
    st.dataframe(
        style_clean_table(
            show_df[["SYMBOL", "Sector", "CLOSE_PRICE", "CHG_%", "DELIV_PER", "TURNOVER_CR", "TTL_TRD_QNTY", "Chart"]],
            signed_cols=["CHG_%"],
            fmt_map=COMMON_FMT,
        ),
        column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
        hide_index=True,
        **FULL_W,
    )

# ===================================================
# TAB 3: DEEP PATTERNS (FULL NIFTY 500 — NO 12/25 CAP!)
# ===================================================
with tab3:
    st.subheader("🎯 Deep Patterns • Full Nifty 500 • Candles • EMA 20/50 • HM Signal")
    dp_c1, dp_c2 = st.columns(2)
    with dp_c1:
        dp_source = st.radio(
            "Scan Source:",
            ["Nifty 500 (Full ~500)", "Tab 2 Delivery Filtered (All)", "Custom Watchlist"],
            horizontal=True,
        )
    with dp_c2:
        dp_filter = st.selectbox(
            "Pattern Filter:",
            [
                "Sab Matching (All)",
                "Sirf Pre-Breakout / Fresh Breakout",
                "Sirf Chart Pattern Wale",
                "Sirf Candle Pattern Wale (Bullish)",
                "Sirf Candle Pattern Wale (Bearish)",
                "Sirf HM Strong Momentum",
                "Sirf Bullish EMA (20>50)",
                "Sirf Bearish EMA (20<50)",
            ],
        )

    if dp_source == "Nifty 500 (Full ~500)":
        dp_df = n500_snap.copy()
    elif dp_source == "Tab 2 Delivery Filtered (All)":
        deliv_syms = filtered["SYMBOL"].tolist()
        in_n500 = n500_snap[n500_snap["SYMBOL"].isin(deliv_syms)]
        missing = [s for s in deliv_syms if s not in set(n500_snap["SYMBOL"].tolist())]
        if missing:
            extra_hist = download_universe_history(missing[:150], period="1y", interval="1d", batch_size=50, label="Extra Delivery Stocks")
            extra_snap = build_technical_snapshot(extra_hist, bhav_lookup, sector_map)
            dp_df = pd.concat([in_n500, extra_snap], ignore_index=True)
        else:
            dp_df = in_n500.copy()
    else:
        custom_input = st.text_area(
            "NSE Symbols (comma laga kar):",
            value="HAL, BEL, GRSE, HAVELLS, KOTAKBANK, FEDERALBNK, DEEPAKNTR, NETWEB, PARAS, FINCABLES",
            height=70,
        )
        custom_syms = [s.strip().upper().replace(".NS", "") for s in custom_input.replace("\n", ",").split(",") if s.strip()]
        if st.button("🔍 Scan Custom Watchlist", type="primary"):
            c_hist = download_universe_history(custom_syms, period="1y", interval="1d", batch_size=50, label="Custom Watchlist")
            st.session_state["custom_dp_df"] = build_technical_snapshot(c_hist, bhav_lookup, sector_map)
        dp_df = st.session_state.get("custom_dp_df", pd.DataFrame())

    if not dp_df.empty:
        if dp_filter == "Sirf Pre-Breakout / Fresh Breakout":
            dp_df = dp_df[dp_df["Entry Setup"].str.contains("Breakout", na=False)]
        elif dp_filter == "Sirf Chart Pattern Wale":
            dp_df = dp_df[dp_df["Chart Pattern"] != "—"]
        elif dp_filter == "Sirf Candle Pattern Wale (Bullish)":
            dp_df = dp_df[dp_df["Candle Pattern"].str.contains("🟢", na=False)]
        elif dp_filter == "Sirf Candle Pattern Wale (Bearish)":
            dp_df = dp_df[dp_df["Candle Pattern"].str.contains("🔴", na=False)]
        elif dp_filter == "Sirf HM Strong Momentum":
            dp_df = dp_df[dp_df["HM Signal"] == "🟢 Strong Momentum"]
        elif dp_filter == "Sirf Bullish EMA (20>50)":
            dp_df = dp_df[dp_df["EMA 20/50"].str.contains("🟢", na=False)]
        elif dp_filter == "Sirf Bearish EMA (20<50)":
            dp_df = dp_df[dp_df["EMA 20/50"].str.contains("🔴", na=False)]

        st.caption(f"Total Matching Stocks: **{len(dp_df)}**")
        dp_cols = [
            "SYMBOL", "Sector", "Price (₹)", "Chg %", "Deliv %", "Turn (₹ Cr)",
            "Mom Score", "EMA 20/50", "HM Signal", "Entry Setup", "Chart Pattern",
            "Candle Pattern", "RSI(14)", "Vol x", "Chart"
        ]
        st.dataframe(
            style_clean_table(
                dp_df[dp_cols],
                badge_cols=["EMA 20/50", "HM Signal", "Entry Setup", "Chart Pattern", "Candle Pattern"],
                signed_cols=["Chg %"],
                rsi_cols=["RSI(14)"],
                fmt_map=COMMON_FMT,
            ),
            column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
            hide_index=True,
            **FULL_W,
        )
    else:
        st.info("Is filter mein abhi koi match nahi mila ya Custom Watchlist scan button dabayein.")

# ===================================================
# TAB 4: HILEGA MILEGA + BOLLINGER BANDS (NIFTY 500 DEFAULT)
# ===================================================
with tab4:
    st.subheader("⚡ Hilega Milega + Bollinger Bands Screener (Nifty 500 + Candles)")
    st.caption("RSI(9) • 3 EMA • 21 WMA • BB(20, 2) — Fresh Entry, Momentum, Advanced Breakout & Exit Alerts")

    hm_c1, hm_c2, hm_c3 = st.columns(3)
    with hm_c1:
        hm_source = st.selectbox(
            "Stock Source",
            ["Nifty 500 (Full)", "Nifty 200", "Nifty 50", "Tab 2 Delivery Filtered", "Custom Watchlist"],
            index=0,
        )
    with hm_c2:
        hm_direction = st.radio("Direction", ["Bullish (Long)", "Bearish (Short)"], horizontal=True)
    with hm_c3:
        hm_interval = st.selectbox("Timeframe", ["1d", "1h", "1wk"], index=0)

    hm_period_map = {"1d": "1y", "1h": "3mo", "1wk": "3y"}
    hm_default_bb = {"1d": 4.0, "1h": 1.5, "1wk": 8.0}[hm_interval]

    hm_custom = ""
    if hm_source == "Custom Watchlist":
        hm_custom = st.text_area(
            "HM Watchlist (comma/newline):",
            value="HAL, BEL, GRSE, DEEPAKNTR, PARAS, HAVELLS, RELIANCE, TCS, HDFCBANK, INFY, SBIN, TITAN, TRENT",
            height=70,
        )

    with st.expander("⚙️ Advanced Filters & Position Sizing"):
        f1, f2, f3 = st.columns(3)
        with f1:
            hm_avoid_squeeze = st.checkbox("Sideways Filter (Avoid BB Squeeze)", value=True)
            hm_min_bb = st.slider("Min BB Width (%)", 0.5, 15.0, float(hm_default_bb), 0.5)
        with f2:
            hm_fresh_win = st.slider("Fresh Cross Window (candles)", 1, 5, 2)
            hm_mom_gap = st.slider("Min Momentum Gap (RSI-WMA)", 2.0, 20.0, 6.0, 1.0)
        with f3:
            hm_adv_lb = st.slider("Pullback Lookback (candles)", 6, 25, 12)
            hm_capital = st.number_input("Capital (₹)", min_value=5000, max_value=10000000, value=25000, step=5000)
            hm_risk = st.slider("Risk per Trade (%)", 0.5, 5.0, 2.0, 0.5)

    def _get_hm_data():
        if hm_source == "Nifty 500 (Full)" and hm_interval == "1d" and n500_hist:
            return n500_hist
        if hm_source == "Nifty 500 (Full)":
            syms = n500_syms
        elif hm_source == "Nifty 200":
            s200, _, _ = fetch_nifty_index_with_sector("ind_nifty200list.csv")
            syms = s200 if s200 else n500_syms[:200]
        elif hm_source == "Nifty 50":
            s50, _, _ = fetch_nifty_index_with_sector("ind_nifty50list.csv")
            syms = s50 if s50 else n500_syms[:50]
        elif hm_source == "Tab 2 Delivery Filtered":
            syms = filtered["SYMBOL"].tolist()
        else:
            tokens = hm_custom.replace("\n", ",").replace(" ", ",").split(",")
            syms = list(dict.fromkeys([t.strip().upper().replace(".NS", "") for t in tokens if t.strip()]))
        return download_universe_history(syms, period=hm_period_map[hm_interval], interval=hm_interval, batch_size=50, label=hm_source)

    run_hm_click = st.button("🚀 Run Hilega Milega Scan", type="primary")
    auto_init_hm = ("hm_results" not in st.session_state) and (hm_source == "Nifty 500 (Full)") and (hm_interval == "1d") and bool(n500_hist)

    if run_hm_click or auto_init_hm:
        hm_data = _get_hm_data()
        hm_fresh, hm_mom, hm_adv, hm_exit, hm_cache = run_hm_scans(
            hm_data, sector_map, hm_direction, hm_avoid_squeeze, hm_min_bb,
            hm_mom_gap, hm_adv_lb, hm_fresh_win, float(hm_capital), float(hm_risk)
        )
        st.session_state["hm_results"] = {
            "fresh": hm_fresh, "mom": hm_mom, "adv": hm_adv, "exit": hm_exit,
            "cache": hm_cache, "interval": hm_interval, "direction": hm_direction,
            "scanned_count": len(hm_cache),
        }

    if "hm_results" in st.session_state:
        hr = st.session_state["hm_results"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Scanned", hr["scanned_count"])
        m2.metric("Fresh Entry", len(hr["fresh"]))
        m3.metric("Momentum", len(hr["mom"]))
        m4.metric("Adv Breakout", len(hr["adv"]))
        m5.metric("Exit / Alerts", len(hr["exit"]))

        ht1, ht2, ht3, ht4, ht5 = st.tabs([
            "🟢 Fresh Entry", "🔥 Momentum", "⚡ Adv Breakout", "⚠️ Exit / Alerts", "📊 Chart Viewer"
        ])
        for tab_obj, key, cap, empty_msg in [
            (ht1, "fresh", "RSI(9) & 3 EMA fresh 50 cross + Price 20 SMA ke side + Confirmation candle.", "Koi Fresh Entry setup nahi mila. 'Fresh Cross Window' ya 'Min BB Width' adjust karein."),
            (ht2, "mom", "Teeno lines (RSI 9, 3 EMA, 21 WMA) 50 ke same side aur s
