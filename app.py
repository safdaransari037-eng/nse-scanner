import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import xml.etree.ElementTree as ET
import urllib.parse
import io
from datetime import datetime, timedelta

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

st.set_page_config(page_title="My NSE Pro Scanner", layout="wide")

st.title("📈 My Personal NSE Pro Scanner")
st.caption("High Delivery (₹ Cr) • Bullish/Bearish Patterns • EMA 20/50 • Hilega Milega + BB • Fundamentals • Hindi News & Guidance")

# ---------------------------------------------------
# HELPER: LINKS & GREEN / RED COLOR STYLING
# ---------------------------------------------------
def tv_link(symbol):
    tv_sym = str(symbol).strip().upper().replace(".NS", "").replace("&", "_").replace("-", "_")
    return f"https://in.tradingview.com/chart/?symbol=NSE:{urllib.parse.quote(tv_sym)}"

def color_bull_bear(val):
    s = str(val)
    if any(k in s for k in ["🟡", "Warning", "Average", "Sideways", "Doji"]):
        return "background-color: rgba(255, 193, 7, 0.20); color: #ffd54f; font-weight: bold;"
    elif any(k in s for k in [
        "🟢", "Bullish", "Strong", "Pre-Breakout", "Fresh Breakout",
        "Fresh + Add-On", "Adv Breakout", "Support", "Hammer",
        "VCP", "Cup", "Double Bottom", "Ascending"
    ]):
        return "background-color: rgba(0, 200, 83, 0.22); color: #00e676; font-weight: bold;"
    elif any(k in s for k in [
        "🔴", "Bearish", "Weak", "Shooting Star", "Double Top",
        "Downtrend", "Breakdown", "Exit", "Fresh Short"
    ]):
        return "background-color: rgba(255, 23, 68, 0.22); color: #ff5252; font-weight: bold;"
    return ""

def color_hm_chg(val):
    try:
        v = float(val)
        if v > 0:
            return "background-color: rgba(0, 200, 83, 0.18); color: #00e676; font-weight: bold;"
        elif v < 0:
            return "background-color: rgba(255, 23, 68, 0.18); color: #ff5252; font-weight: bold;"
    except Exception:
        pass
    return ""

def color_hm_rsi(val):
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

# ---------------------------------------------------
# 1. NSE OFFICIAL BHAVCOPY FETCHER (WITH TURNOVER IN CRORES)
# ---------------------------------------------------
@st.cache_data(ttl=3600)
def fetch_latest_nse_bhavcopy():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/csv,*/*"
    }
    today = datetime.now()
    for i in range(7):
        check_date = today - timedelta(days=i)
        date_str = check_date.strftime("%d%m%Y")
        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{date_str}.csv"
        try:
            res = requests.get(url, headers=headers, timeout=10)
            if res.status_code == 200 and "SYMBOL" in res.text:
                df = pd.read_csv(io.StringIO(res.text))
                df.columns = df.columns.str.strip()
                df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
                df["SERIES"] = df["SERIES"].astype(str).str.strip()
                df = df[df["SERIES"] == "EQ"].copy()

                num_cols = ["PREV_CLOSE", "CLOSE_PRICE", "TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER"]
                for col in num_cols:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

                df.dropna(subset=["PREV_CLOSE", "CLOSE_PRICE", "DELIV_PER"], inplace=True)
                df["CHG_%"] = ((df["CLOSE_PRICE"] - df["PREV_CLOSE"]) / df["PREV_CLOSE"] * 100).round(2)
                df["TURNOVER_CR"] = ((df["CLOSE_PRICE"] * df["TTL_TRD_QNTY"]) / 1e7).round(2)
                df["Chart"] = df["SYMBOL"].apply(tv_link)
                return df, check_date.strftime("%d-%b-%Y")
        except Exception:
            continue
    return None, None

# ---------------------------------------------------
# 2. CANDLESTICK PATTERN DETECTOR (BULLISH + BEARISH)
# ---------------------------------------------------
def detect_candle_pattern(hist):
    c = hist.iloc[-1]
    p = hist.iloc[-2]

    body = abs(c["Close"] - c["Open"])
    total_range = c["High"] - c["Low"]
    if total_range == 0:
        return "—"

    upper_wick = c["High"] - max(c["Close"], c["Open"])
    lower_wick = min(c["Close"], c["Open"]) - c["Low"]

    # Bullish Patterns
    if (p["Close"] < p["Open"]) and (c["Close"] > c["Open"]) and (c["Open"] <= p["Close"]) and (c["Close"] >= p["Open"]):
        return "🟢 Bullish Engulfing"
    if (lower_wick >= 2 * body) and (upper_wick <= 0.35 * body) and (body > 0):
        return "🟢 Hammer (Bullish)"
    if (c["Close"] > c["Open"]) and (body >= 0.85 * total_range):
        return "🟢 Bullish Marubozu"

    # Bearish Patterns
    if (p["Close"] > p["Open"]) and (c["Close"] < c["Open"]) and (c["Open"] >= p["Close"]) and (c["Close"] <= p["Open"]):
        return "🔴 Bearish Engulfing"
    if (upper_wick >= 2 * body) and (lower_wick <= 0.35 * body) and (body > 0):
        return "🔴 Shooting Star (Bearish)"
    if (c["Close"] < c["Open"]) and (body >= 0.85 * total_range):
        return "🔴 Bearish Marubozu"

    if body <= 0.1 * total_range:
        return "🟡 Doji (Indecision)"
    return "—"

# ---------------------------------------------------
# 3. CHART PATTERN DETECTOR (BULLISH + BEARISH)
# ---------------------------------------------------
def detect_chart_pattern(hist):
    if len(hist) < 60:
        return "—"

    closes = hist["Close"].values
    highs = hist["High"].values
    lows = hist["Low"].values

    # Bullish: VCP
    r1 = (highs[-30:-20].max() - lows[-30:-20].min()) / closes[-21]
    r2 = (highs[-20:-10].max() - lows[-20:-10].min()) / closes[-11]
    r3 = (highs[-10:].max() - lows[-10:].min()) / closes[-1]
    if (r1 > r2 > r3) and (r3 <= 0.08) and (closes[-1] >= highs[-30:].max() * 0.94):
        return "🟢 VCP (Bullish)"

    # Bullish: Cup & Handle
    left_high = highs[-60:-40].max()
    cup_low = lows[-40:-15].min()
    right_high = highs[-15:-5].max()
    handle_low = lows[-5:].min()
    cup_depth = (left_high - cup_low) / left_high
    if (
        0.12 <= cup_depth <= 0.35
        and abs(left_high - right_high) / left_high <= 0.06
        and handle_low > cup_low
        and closes[-1] >= right_high * 0.95
    ):
        return "🟢 Cup & Handle"

    # Bullish: Double Bottom
    low1 = lows[-50:-25].min()
    low2 = lows[-25:-5].min()
    mid_high = highs[-35:-10].max()
    if (
        abs(low1 - low2) / low1 <= 0.035
        and (mid_high - low1) / low1 >= 0.08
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
        abs(high1 - high2) / high1 <= 0.035
        and (high1 - mid_low) / high1 >= 0.08
        and closes[-1] <= mid_low * 1.04
    ):
        return "🔴 Double Top (Bearish)"

    return "—"

# ---------------------------------------------------
# 4. HILEGA MILEGA + BOLLINGER BANDS ENGINE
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

def calc_wma(series, length=21):
    weights = np.arange(1, length + 1, dtype=float)
    w_sum = weights.sum()
    return series.rolling(length).apply(lambda x: np.dot(x, weights) / w_sum, raw=True)

def add_hm_indicators(hist_df):
    out = hist_df.copy()
    close = out["Close"].squeeze()
    vol = out["Volume"].squeeze()

    out["hm_rsi"] = calc_rsi_wilder(close, 9)                     # Black Line
    out["hm_ema3"] = out["hm_rsi"].ewm(span=3, adjust=False).mean()  # Green Line
    out["hm_wma21"] = calc_wma(out["hm_rsi"], 21)                 # Red Line

    out["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    out["bb_upper"] = out["bb_mid"] + 2.0 * bb_std
    out["bb_lower"] = out["bb_mid"] - 2.0 * bb_std
    out["bb_width_pct"] = ((out["bb_upper"] - out["bb_lower"]) / out["bb_mid"]) * 100.0
    out["bb_width_q25"] = out["bb_width_pct"].rolling(50).quantile(0.25)

    vol_sma20 = vol.rolling(20).mean()
    out["vol_ratio"] = vol / vol_sma20.replace(0.0, np.nan)
    return out

def get_quick_hm_signal(hist_df):
    hm = add_hm_indicators(hist_df)
    if len(hm) < 35 or hm[["hm_rsi", "hm_ema3", "hm_wma21", "bb_mid"]].iloc[-1].isna().any():
        return "—"
    c = hm.iloc[-1]
    rsi, ema3, wma21 = float(c["hm_rsi"]), float(c["hm_ema3"]), float(c["hm_wma21"])
    close, bb_mid = float(c["Close"]), float(c["bb_mid"])

    if rsi >= 85 and wma21 > rsi:
        return "🟡 Top Warning"
    elif rsi <= 15 and wma21 < rsi:
        return "🟡 Bottom Warning"
    elif rsi > 50 and ema3 > 50 and wma21 > 50 and rsi > ema3 > wma21:
        return "🟢 Strong Momentum"
    elif rsi > 50 and ema3 > 50 and close > bb_mid:
        return "🟢 HM Bullish"
    elif rsi < 50 and ema3 < 50 and wma21 < 50 and rsi < ema3 < wma21:
        return "🔴 Strong Bearish"
    elif rsi < 50 and ema3 < 50 and close < bb_mid:
        return "🔴 HM Bearish"
    return "🟡 Sideways/Wait"

INDEX_URLS = {
    "Nifty 50": ("https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv", 50),
    "Nifty 200": ("https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv", 200),
    "Nifty 500": ("https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv", 500),
}

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nse_index_csv(index_name):
    url, _ = INDEX_URLS[index_name]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        idf = pd.read_csv(io.StringIO(res.text))
        idf.columns = [c.strip() for c in idf.columns]
        syms = idf["Symbol"].dropna().astype(str).str.strip().str.upper().unique().tolist()
        syms = [s for s in syms if s and s != "DUMMY"]
        if len(syms) >= 10:
            return syms
    except Exception:
        pass
    return []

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
    return sub

@st.cache_data(ttl=1800, show_spinner=False)
def _download_hm_batch(batch_tuple, period, interval):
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
        for t in yf_tickers:
            t_df = extract_ticker_df(raw, t)
            if not t_df.empty and len(t_df) >= 75:
                out[t.replace(".NS", "")] = t_df
    except Exception:
        pass
    return out

def download_hm_universe(symbols, period, interval, batch_size=50):
    data_map = {}
    total_batches = int(np.ceil(len(symbols) / batch_size))
    prog = st.progress(0.0, text="Hilega Milega data download ho raha hai...")
    for i in range(total_batches):
        batch = tuple(symbols[i * batch_size : (i + 1) * batch_size])
        data_map.update(_download_hm_batch(batch, period, interval))
        prog.progress((i + 1) / total_batches, text=f"Batch {i + 1}/{total_batches} complete...")
    prog.empty()
    return data_map

def run_hm_scans(
    data_map, direction, avoid_squeeze, min_bb_width,
    min_mom_gap, adv_lookback, fresh_window, capital, risk_pct
):
    fresh_rows, mom_rows, adv_rows, exit_rows = [], [], [], []
    ind_cache = {}

    is_bull = direction == "Bullish (Long)"
    max_risk_amt = capital * (risk_pct / 100.0)

    for sym, raw_df in data_map.items():
        hm_df = add_hm_indicators(raw_df)
        check_cols = ["hm_rsi", "hm_ema3", "hm_wma21", "bb_mid", "bb_width_q25"]
        if len(hm_df) < max(60, adv_lookback + 25) or hm_df[check_cols].iloc[-4:].isna().any().any():
            continue

        # Memory-friendly cache for Chart Viewer (last 160 bars)
        ind_cache[sym] = hm_df.tail(160).copy()

        c = hm_df.iloc[-1]
        p1 = hm_df.iloc[-2]
        p2 = hm_df.iloc[-3]

        close, opn, low, high = float(c["Close"]), float(c["Open"]), float(c["Low"]), float(c["High"])
        prev_close = float(p1["Close"])
        chg_pct = ((close - prev_close) / prev_close * 100.0) if prev_close else 0.0

        rsi, ema3, wma21 = float(c["hm_rsi"]), float(c["hm_ema3"]), float(c["hm_wma21"])
        bb_mid, bb_upper, bb_lower = float(c["bb_mid"]), float(c["bb_upper"]), float(c["bb_lower"])
        bb_w, bb_q25 = float(c["bb_width_pct"]), float(c["bb_width_q25"])
        vol_ratio = float(c["vol_ratio"]) if pd.notna(c["vol_ratio"]) else 1.0

        is_squeeze = (bb_w < bb_q25) or (bb_w < min_bb_width)
        pass_squeeze = (not avoid_squeeze) or (not is_squeeze)

        def sizing(sl_price):
            dist = (close - sl_price) if is_bull else (sl_price - close)
            if dist <= 0:
                return 0.0, 0
            return round(dist, 2), int(max_risk_amt // dist)

        base = {
            "SYMBOL": sym,
            "LTP (₹)": round(close, 2),
            "Chg %": round(chg_pct, 2),
            "RSI(9)": round(rsi, 1),
            "EMA(3)": round(ema3, 1),
            "WMA(21)": round(wma21, 1),
            "20 SMA (₹)": round(bb_mid, 2),
            "BB W%": round(bb_w, 2),
            "Vol x": round(vol_ratio, 2),
            "Chart": tv_link(sym),
        }

        if is_bull:
            sl_val = round(min(bb_mid, low), 2) if close > bb_mid else round(low, 2)
            risk_sh, qty = sizing(sl_val)
            tgt_1_2 = round(close + 2 * risk_sh, 2) if risk_sh > 0 else round(bb_upper, 2)

            # 1. Fresh Entry Scan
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

            # 2. Strong Momentum Scan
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

            # 3. Advanced Higher-High Breakout Scan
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

            # 4. Caution / Exit Alerts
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

    fresh_df = pd.DataFrame(fresh_rows)
    mom_df = pd.DataFrame(mom_rows)
    adv_df = pd.DataFrame(adv_rows)
    exit_df = pd.DataFrame(exit_rows)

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

def render_hm_table(hm_table, empty_msg):
    if hm_table.empty:
        st.info(empty_msg)
        return
    styled = hm_table.style.map(color_hm_chg, subset=["Chg %"])
    styled = styled.map(color_hm_rsi, subset=["RSI(9)"])
    if "Setup" in hm_table.columns:
        styled = styled.map(color_bull_bear, subset=["Setup"])
    if "Alert" in hm_table.columns:
        styled = styled.map(color_bull_bear, subset=["Alert"])

    st.dataframe(
        styled,
        column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
        hide_index=True,
        use_container_width=True,
    )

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
    fig.add_trace(go.Candlestick(x=x_labels, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"], name="Price", increasing_line_color="#16a34a", decreasing_line_color="#dc2626"), row=1, col=1)

    rsi_vals = sub["hm_rsi"].to_numpy()
    mid_50 = np.full(len(x_labels), 50.0)
    fig.add_trace(go.Scatter(x=x_labels, y=mid_50, line=dict(width=0), hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=np.where(rsi_vals >= 50, rsi_vals, 50.0), line=dict(width=0), fill="tonexty", fillcolor="rgba(236,72,153,0.22)", hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=mid_50, line=dict(width=0), hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=np.where(rsi_vals < 50, rsi_vals, 50.0), line=dict(width=0), fill="tonexty", fillcolor="rgba(59,130,246,0.22)", hoverinfo="skip", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=mid_50, line=dict(color="#94a3b8", width=1, dash="dash"), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=sub["hm_rsi"], line=dict(color="#e2e8f0", width=1.8), name="RSI 9"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=sub["hm_ema3"], line=dict(color="#22c55e", width=1.6), name="3 EMA"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_labels, y=sub["hm_wma21"], line=dict(color="#ef4444", width=1.8), name="21 WMA"), row=2, col=1)

    fig.update_layout(
        height=580,
        margin=dict(l=10, r=10, t=40, b=15),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )
    fig.update_xaxes(type="category", nticks=10)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig

# ---------------------------------------------------
# 5. DEEP STOCK ANALYZER (EMA 20/50 + HM + CRORES + FUNDAMENTALS)
# ---------------------------------------------------
def analyze_stock_deep(symbol):
    try:
        ticker = yf.Ticker(f"{symbol}.NS")
        hist = ticker.history(period="6mo")
        if hist.empty or len(hist) < 60:
            return None

        hist["EMA20"] = hist["Close"].ewm(span=20, adjust=False).mean()
        hist["EMA50"] = hist["Close"].ewm(span=50, adjust=False).mean()

        delta = hist["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = (100 - (100 / (1 + rs))).iloc[-1]

        last = hist.iloc[-1]
        prev = hist.iloc[-2]
        close = round(float(last["Close"]), 2)
        ema20, ema50 = float(last["EMA20"]), float(last["EMA50"])
        p_ema20, p_ema50 = float(prev["EMA20"]), float(prev["EMA50"])

        # EMA 20/50 Crossover Status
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

        # Pre-Breakout Entry Logic
        high_20 = float(hist["High"].iloc[-21:-1].max())
        low_20 = float(hist["Low"].iloc[-21:-1].min())
        dist_from_high = ((high_20 - close) / high_20) * 100
        last_5_range = ((hist["High"].iloc[-5:].max() - hist["Low"].iloc[-5:].min()) / close) * 100
        avg_vol_20 = hist["Volume"].iloc[-21:-1].mean()

        if (close > ema20 > ema50) and (0 <= dist_from_high <= 4.5) and (last_5_range <= 7.5):
            setup = "🟢 Pre-Breakout Entry"
        elif (close > high_20) and (last["Volume"] >= 1.5 * avg_vol_20):
            setup = "🟢 Fresh Breakout + Vol"
        elif (close > ema50) and (abs(close - ema20) / ema20 <= 0.018):
            setup = "🟢 20 EMA Support"
        elif close < low_20:
            setup = "🔴 Breakdown (Bearish)"
        else:
            setup = "—"

        candle = detect_candle_pattern(hist)
        chart_pat = detect_chart_pattern(hist)
        hm_sig = get_quick_hm_signal(hist)

        # Fundamentals + Market Cap in Crores
        info = ticker.info or {}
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
            "Price (₹)": close,
            "MCap (₹ Cr)": int(mcap_cr) if mcap_cr else None,
            "Fundamentals": fund_tag,
            "ROE %": round(roe * 100, 1) if roe else None,
            "D/E": round(dte / 100, 2) if dte else None,
            "PE": round(pe, 1) if pe else None,
            "Sales Gr %": round(rev_g * 100, 1) if rev_g else None,
            "RSI": round(float(rsi), 1) if pd.notna(rsi) else None,
            "EMA 20/50": ema_status,
            "HM Signal": hm_sig,
            "Entry Setup": setup,
            "Chart Pattern": chart_pat,
            "Candle Pattern": candle,
            "Chart": tv_link(symbol)
        }
    except Exception:
        return None

# ---------------------------------------------------
# 6. HINDI NEWS & COMPANY GUIDANCE FETCHER (GOOGLE NEWS RSS)
# ---------------------------------------------------
@st.cache_data(ttl=1800)
def fetch_google_news(query, lang="hi"):
    q = urllib.parse.quote(query)
    if lang == "hi":
        url = f"https://news.google.com/rss/search?q={q}&hl=hi&gl=IN&ceid=IN:hi"
    else:
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        res = requests.get(url, timeout=10)
        root = ET.fromstring(res.content)
        items = []
        for item in root.findall(".//item")[:8]:
            items.append({
                "title": item.find("title").text,
                "link": item.find("link").text,
                "date": item.find("pubDate").text[:16] if item.find("pubDate") is not None else ""
            })
        return items
    except Exception:
        return []

# ---------------------------------------------------
# 7. IPO GMP SCRAPER
# ---------------------------------------------------
@st.cache_data(ttl=1800)
def fetch_ipo_gmp_table(url):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        res = requests.get(url, headers=headers, timeout=12)
        if res.status_code == 200:
            tables = pd.read_html(io.StringIO(res.text))
            if tables:
                tables.sort(key=lambda t: len(t), reverse=True)
                return tables[0]
    except Exception:
        return None
    return None

# ---------------------------------------------------
# MAIN APP UI
# ---------------------------------------------------
with st.spinner("NSE se latest data load ho raha hai..."):
    df, data_date = fetch_latest_nse_bhavcopy()

if df is None:
    st.error("NSE server se data fetch nahi ho paaya. Thodi der baad refresh karein.")
    st.stop()

st.success(f"Data Updated: **{data_date}** | Total EQ Stocks: **{len(df)}**")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔥 Delivery & Gainers",
    "🎯 Deep Patterns (G/R)",
    "💎 Fundamental List",
    "📰 Hindi News & Guidance",
    "📢 IPO GMP",
    "⚡ Hilega Milega + BB",
])

# --- TAB 1: HIGH DELIVERY + GAINERS / LOSERS ---
with tab1:
    view_type = st.radio("View chunein:", ["High Delivery + ₹ Cr", "Top 25 Gainers", "Top 25 Losers"], horizontal=True)

    if view_type == "High Delivery + ₹ Cr":
        c1, c2, c3 = st.columns(3)
        with c1:
            min_price = st.number_input("Min Price (₹)", value=50, step=10)
        with c2:
            min_deliv = st.slider("Min Delivery %", 30, 95, 60)
        with c3:
            min_turn_cr = st.number_input("Min Turnover (₹ Cr)", value=10, step=5)

        only_green = st.checkbox("Sirf Green (Positive %) stocks dikhayein", value=True)
        filtered = df[
            (df["CLOSE_PRICE"] >= min_price) &
            (df["DELIV_PER"] >= min_deliv) &
            (df["TURNOVER_CR"] >= min_turn_cr)
        ]
        if only_green:
            filtered = filtered[filtered["CHG_%"] > 0]
        filtered = filtered.sort_values(by="DELIV_PER", ascending=False)
        show_df = filtered
    elif view_type == "Top 25 Gainers":
        show_df = df[df["TURNOVER_CR"] >= 5].sort_values(by="CHG_%", ascending=False).head(25)
        filtered = show_df
    else:
        show_df = df[df["TURNOVER_CR"] >= 5].sort_values(by="CHG_%", ascending=True).head(25)
        filtered = show_df

    st.dataframe(
        show_df[["SYMBOL", "CLOSE_PRICE", "CHG_%", "DELIV_PER", "TURNOVER_CR", "TTL_TRD_QNTY", "Chart"]],
        column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
        hide_index=True,
        use_container_width=True
    )

# --- TAB 2: DEEP SCANNER (BULLISH / BEARISH + EMA 20/50 + HM SIGNAL + PRE-BREAKOUT) ---
with tab2:
    st.subheader("Bullish / Bearish Patterns • EMA 20/50 • HM Signal • Pre-Breakout Entry")
    scan_mode = st.radio("Scan Source:", ["Tab 1 ke Top Delivery Stocks", "Custom Watchlist"], horizontal=True)

    if scan_mode == "Tab 1 ke Top Delivery Stocks":
        max_stocks = st.slider("Kitne stocks scan karein?", 5, 25, 12)
        symbols_to_scan = filtered["SYMBOL"].head(max_stocks).tolist()
    else:
        custom_input = st.text_area(
            "NSE Symbols (comma laga kar):",
            value="HAL, BEL, GRSE, HAVELLS, KOTAKBANK, FEDERALBNK, DEEPAKNTR, NETWEB, PARAS, FINCABLES"
        )
        symbols_to_scan = [s.strip().upper() for s in custom_input.split(",") if s.strip()]

    if st.button("🔍 Run Bullish/Bearish Deep Scan", type="primary"):
        results = []
        progress = st.progress(0)
        status_text = st.empty()

        for idx, sym in enumerate(symbols_to_scan):
            status_text.text(f"Scanning {sym} ({idx + 1}/{len(symbols_to_scan)})...")
            res = analyze_stock_deep(sym)
            if res:
                results.append(res)
            progress.progress((idx + 1) / len(symbols_to_scan))

        status_text.empty()
        progress.empty()

        if results:
            res_df = pd.DataFrame(results)
            cols_order = [
                "SYMBOL", "Price (₹)", "MCap (₹ Cr)", "Fundamentals", "EMA 20/50",
                "HM Signal", "Entry Setup", "Chart Pattern", "Candle Pattern", "RSI", "Chart"
            ]
            res_df = res_df[cols_order]
            styled = res_df.style.map(
                color_bull_bear,
                subset=["Fundamentals", "EMA 20/50", "HM Signal", "Entry Setup", "Chart Pattern", "Candle Pattern"]
            )
            st.dataframe(
                styled,
                column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
                hide_index=True,
                use_container_width=True
            )
        else:
            st.error("Data fetch nahi ho paaya. Thodi der baad try karein.")

# --- TAB 3: FUNDAMENTAL STOCK LIST ---
with tab3:
    st.subheader("💎 Strong Fundamental Stock List (MCap in ₹ Crores)")
    fund_watchlist = st.text_area(
        "Fundamental Check List (aap apne stocks add kar sakte hain):",
        value="HAL, BEL, GRSE, HAVELLS, DEEPAKNTR, NETWEB, ELGIEQUIP, FINCABLES, KOTAKBANK, FEDERALBNK, TCS, TITAN, TRENT, BDL"
    )
    only_strong = st.checkbox("Sirf 🟢 Strong Fundamental stocks dikhayein", value=False)

    if st.button("💎 Scan Fundamentals", type="primary"):
        syms = [s.strip().upper() for s in fund_watchlist.split(",") if s.strip()]
        f_res = []
        prog = st.progress(0)
        for i, s in enumerate(syms):
            r = analyze_stock_deep(s)
            if r:
                f_res.append(r)
            prog.progress((i + 1) / len(syms))
        prog.empty()

        if f_res:
            fdf = pd.DataFrame(f_res)
            if only_strong:
                fdf = fdf[fdf["Fundamentals"] == "🟢 Strong"]
            f_cols = ["SYMBOL", "Price (₹)", "MCap (₹ Cr)", "Fundamentals", "ROE %", "D/E", "PE", "Sales Gr %", "EMA 20/50", "Chart"]
            fdf = fdf[f_cols]
            st.dataframe(
                fdf.style.map(color_bull_bear, subset=["Fundamentals", "EMA 20/50"]),
                column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
                hide_index=True,
                use_container_width=True
            )

# --- TAB 4: HINDI NEWS & COMPANY GUIDANCE ---
with tab4:
    st.subheader("📰 Stock Hindi News & Company Guidance")
    news_sym = st.text_input("Stock ka naam ya NSE Symbol likhein (jaise HAL, GRSE, BEL, TATAMOTORS):", value="HAL").strip().upper()

    if st.button("📰 Fetch Hindi News & Guidance", type="primary"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"### 🇮🇳 {news_sym} Latest Hindi News")
            hi_news = fetch_google_news(f"{news_sym} share news", lang="hi")
            if hi_news:
                for n in hi_news:
                    st.markdown(f"- **[{n['title']}]({n['link']})**  \n  <small>{n['date']}</small>", unsafe_allow_html=True)
            else:
                st.info("Is stock ki koi taza Hindi news nahi mili.")

        with col_b:
            st.markdown(f"### 📢 {news_sym} Company Guidance / Results / Orders")
            guid_news = fetch_google_news(f"{news_sym} India management guidance OR order book OR quarterly results", lang="en")
            if guid_news:
                for g in guid_news:
                    st.markdown(f"- **[{g['title']}]({g['link']})**  \n  <small>{g['date']}</small>", unsafe_allow_html=True)
            else:
                st.info("Guidance / Results news nahi mili.")

# --- TAB 5: IPO GMP ---
with tab5:
    st.subheader("📢 IPO GMP Tracker")
    gmp_url = st.text_input("Active IPO GMP Page URL:", value="https://www.investorgain.com/report/live-ipo-gmp/331/")

    if st.button("🔄 Fetch Live IPO GMP"):
        with st.spinner("IPO GMP table fetch ho raha hai..."):
            gmp_df = fetch_ipo_gmp_table(gmp_url)
        if gmp_df is not None and not gmp_df.empty:
            st.dataframe(gmp_df, hide_index=True, use_container_width=True)
        else:
            st.warning("Is URL se table auto-fetch nahi ho paaya. Koi doosra active GMP page URL try karein.")

    st.divider()
    st.markdown("**Quick Listing Gain Calculator**")
    c1, c2, c3 = st.columns(3)
    with c1:
        ipo_price = st.number_input("IPO Upper Price Band (₹)", value=100, step=5)
    with c2:
        gmp_val = st.number_input("Current GMP (₹)", value=25, step=5)
    with c3:
        lot_size = st.number_input("Lot Size (Shares)", value=100, step=10)

    if ipo_price > 0:
        est_listing = ipo_price + gmp_val
        gain_pct = round((gmp_val / ipo_price) * 100, 2)
        est_profit = gmp_val * lot_size
        st.info(f"Estimated Listing Price: **₹{est_listing}** | Expected Gain: **{gain_pct}%** | Est. 1 Lot Profit: **₹{est_profit:,}**")

# --- TAB 6: HILEGA MILEGA + BOLLINGER BANDS SCREENER ---
with tab6:
    st.subheader("⚡ Hilega Milega + Bollinger Bands Screener")
    st.caption("RSI(9) • 3 EMA • 21 WMA • BB(20, 2) — Fresh Entry, Momentum, Advanced Breakout & Exit Alerts")

    hm_c1, hm_c2, hm_c3 = st.columns(3)
    with hm_c1:
        hm_source = st.selectbox(
            "Stock Source",
            ["Nifty 50", "Nifty 200", "Nifty 500", "Tab 1 ke Top Delivery Stocks", "Top Turnover (Bhavcopy)", "Custom Watchlist"],
            index=0,
        )
    with hm_c2:
        hm_direction = st.radio("Direction", ["Bullish (Long)", "Bearish (Short)"], horizontal=True)
    with hm_c3:
        hm_interval = st.selectbox("Timeframe", ["1d", "1h", "1wk"], index=0)

    hm_period_map = {"1d": "1y", "1h": "3mo", "1wk": "3y"}
    hm_default_bb = {"1d": 4.0, "1h": 1.5, "1wk": 8.0}[hm_interval]

    hm_custom = ""
    hm_top_n = 50
    if hm_source == "Custom Watchlist":
        hm_custom = st.text_area(
            "HM Watchlist (comma/newline):",
            value="HAL, BEL, GRSE, DEEPAKNTR, PARAS, HAVELLS, RELIANCE, TCS, HDFCBANK, INFY, SBIN, TITAN, TRENT",
            height=75,
        )
    elif hm_source in ("Tab 1 ke Top Delivery Stocks", "Top Turnover (Bhavcopy)"):
        hm_top_n = st.slider("Kitne top stocks scan karein?", 10, 150, 50, step=10)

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

    if st.button("🚀 Run Hilega Milega Scan", type="primary"):
        if hm_source == "Custom Watchlist":
            tokens = hm_custom.replace("\n", ",").replace(" ", ",").split(",")
            hm_syms = list(dict.fromkeys([t.strip().upper().replace(".NS", "") for t in tokens if t.strip()]))
        elif hm_source == "Tab 1 ke Top Delivery Stocks":
            hm_syms = filtered["SYMBOL"].head(hm_top_n).tolist()
        elif hm_source == "Top Turnover (Bhavcopy)":
            hm_syms = df.sort_values("TURNOVER_CR", ascending=False)["SYMBOL"].head(hm_top_n).tolist()
        else:
            hm_syms = fetch_nse_index_csv(hm_source)
            if not hm_syms:
                _, limit = INDEX_URLS[hm_source]
                hm_syms = df.sort_values("TURNOVER_CR", ascending=False)["SYMBOL"].head(limit).tolist()
                st.warning(f"{hm_source} CSV fetch nahi hui, isliye Bhavcopy ke top {limit} Turnover stocks scan ho rahe hain.")

        if not hm_syms:
            st.error("Scan ke liye koi valid symbol nahi mila.")
        else:
            hm_data = download_hm_universe(hm_syms, hm_period_map[hm_interval], hm_interval)
            hm_fresh, hm_mom, hm_adv, hm_exit, hm_cache = run_hm_scans(
                hm_data, hm_direction, hm_avoid_squeeze, hm_min_bb,
                hm_mom_gap, hm_adv_lb, hm_fresh_win, float(hm_capital), float(hm_risk)
            )
            st.session_state["hm_results"] = {
                "fresh": hm_fresh, "mom": hm_mom, "adv": hm_adv, "exit": hm_exit,
                "cache": hm_cache, "interval": hm_interval, "direction": hm_direction,
                "scanned_count": len(hm_cache),
            }

    if "hm_results" not in st.session_state:
        st.info("Upar settings select karke **'🚀 Run Hilega Milega Scan'** button dabayein.")
    else:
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
        with ht1:
            st.caption("RSI(9) & 3 EMA fresh 50 cross + Close 20 SMA ke side + Confirmation candle.")
            render_hm_table(hr["fresh"], "Koi Fresh Entry setup nahi mila. 'Fresh Cross Window' ya 'Min BB Width' adjust karein.")
        with ht2:
            st.caption("Teeno lines (RSI 9, 3 EMA, 21 WMA) 50 ke same side aur strong gap ke saath aligned.")
            render_hm_table(hr["mom"], "Is setting par koi Strong Momentum stock nahi mila.")
        with ht3:
            st.caption("Higher-High Setup: Pullback mein 21 WMA 50 par hold hua, aur RSI wapas 21 WMA cross kar gaya.")
            render_hm_table(hr["adv"], "Koi Advanced Breakout candidate nahi mila. 'Pullback Lookback' badha kar try karein.")
        with ht4:
            st.caption("Top/Bottom Warning (RSI ≥ 85 ya ≤ 15 + WMA cross) aur Full Exit (20 SMA & 50 cross).")
            render_hm_table(hr["exit"], "Abhi koi Exit ya Warning alert nahi hai.")
        with ht5:
            if not PLOTLY_AVAILABLE:
                st.warning("Chart Viewer ke liye `requirements.txt` mein `plotly` add karke app redeploy karein.")
            else:
                found = sorted(
                    set(hr["fresh"]["SYMBOL"].tolist() if not hr["fresh"].empty else [])
                    | set(hr["mom"]["SYMBOL"].tolist() if not hr["mom"].empty else [])
                    | set(hr["adv"]["SYMBOL"].tolist() if not hr["adv"].empty else [])
                    | set(hr["exit"]["SYMBOL"].tolist() if not hr["exit"].empty else [])
                )
                pool = found if found else sorted(hr["cache"].keys())
                if pool:
                    pick = st.selectbox("HM Chart Stock Chunein", pool)
                    bars = st.slider("Candles Dikhao", 40, 150, 80)
                    st.plotly_chart(plot_hm_bb(hr["cache"][pick], pick, hr["interval"], bars=bars), use_container_width=True)
                else:
                    st.info("Chart ke liye koi stock data available nahi hai.")
