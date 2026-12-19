import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import io
from datetime import datetime, timedelta

st.set_page_config(page_title="My NSE Scanner", layout="wide")

st.title("📈 My Personal Stock Scanner")
st.caption("High Delivery • Gainers/Losers • Fundamentals • Chart & Candle Patterns • IPO GMP")

# ---------------------------------------------------
# 1. NSE OFFICIAL BHAVCOPY FETCHER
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
                df["Chart"] = "https://in.tradingview.com/chart/?symbol=NSE:" + df["SYMBOL"]
                return df, check_date.strftime("%d-%b-%Y")
        except Exception:
            continue
    return None, None

# ---------------------------------------------------
# 2. CANDLESTICK PATTERN DETECTOR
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

    if (p["Close"] < p["Open"]) and (c["Close"] > c["Open"]) and (c["Open"] <= p["Close"]) and (c["Close"] >= p["Open"]):
        return "🟢 Bullish Engulfing"
    if (lower_wick >= 2 * body) and (upper_wick <= 0.35 * body) and (body > 0):
        return "🔨 Hammer"
    if (c["Close"] > c["Open"]) and (body >= 0.85 * total_range):
        return "💪 Bullish Marubozu"
    if (upper_wick >= 2 * body) and (lower_wick <= 0.35 * body) and (body > 0):
        return "☄️ Shooting Star"
    if body <= 0.1 * total_range:
        return "➕ Doji"
    return "—"

# ---------------------------------------------------
# 3. CHART PATTERN DETECTOR (PHASE 3)
# ---------------------------------------------------
def detect_chart_pattern(hist):
    if len(hist) < 60:
        return "—"

    closes = hist["Close"].values
    highs = hist["High"].values
    lows = hist["Low"].values

    # A. VCP (Volatility Contraction Pattern): range aur volume dono shrink ho rahe hain
    r1 = (highs[-30:-20].max() - lows[-30:-20].min()) / closes[-21]
    r2 = (highs[-20:-10].max() - lows[-20:-10].min()) / closes[-11]
    r3 = (highs[-10:].max() - lows[-10:].min()) / closes[-1]
    if (r1 > r2 > r3) and (r3 <= 0.08) and (closes[-1] >= highs[-30:].max() * 0.94):
        return "🌀 VCP (Tight Base)"

    # B. Cup & Handle (Rounded base + chhota handle pullback near high)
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
        return "☕ Cup & Handle"

    # C. Double Bottom (W Pattern)
    low1 = lows[-50:-25].min()
    low2 = lows[-25:-5].min()
    mid_high = highs[-35:-10].max()
    if (
        abs(low1 - low2) / low1 <= 0.035
        and (mid_high - low1) / low1 >= 0.08
        and closes[-1] >= mid_high * 0.96
    ):
        return "🇼 Double Bottom"

    # D. Ascending Triangle (Flat resistance + higher lows)
    res_high = highs[-30:].max()
    near_res_count = np.sum(highs[-30:] >= res_high * 0.985)
    low_first = lows[-30:-15].min()
    low_second = lows[-15:].min()
    if (near_res_count >= 2) and (low_second > low_first * 1.03) and (closes[-1] >= res_high * 0.95):
        return "📐 Ascending Triangle"

    return "—"

# ---------------------------------------------------
# 4. DEEP STOCK ANALYZER (FUNDAMENTALS + TECH + PATTERNS)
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
        close = round(float(last["Close"]), 2)
        ema20 = float(last["EMA20"])
        ema50 = float(last["EMA50"])

        high_20 = float(hist["High"].iloc[-21:-1].max())
        dist_from_high = ((high_20 - close) / high_20) * 100
        last_5_range = ((hist["High"].iloc[-5:].max() - hist["Low"].iloc[-5:].min()) / close) * 100
        avg_vol_20 = hist["Volume"].iloc[-21:-1].mean()

        if (close > ema20 > ema50) and (0 <= dist_from_high <= 4.5) and (last_5_range <= 7.5):
            setup = "🎯 Pre-Breakout"
        elif (close > high_20) and (last["Volume"] >= 1.5 * avg_vol_20):
            setup = "🚀 Fresh Breakout"
        elif (close > ema50) and (abs(close - ema20) / ema20 <= 0.018):
            setup = "⚡ 20 EMA Support"
        elif close > ema20 > ema50:
            setup = "📈 Uptrend"
        else:
            setup = "—"

        candle = detect_candle_pattern(hist)
        chart_pat = detect_chart_pattern(hist)

        info = ticker.info or {}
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
            fund_tag = "🔴 Weak/Check"

        return {
            "SYMBOL": symbol,
            "Price": close,
            "Fundamentals": fund_tag,
            "ROE %": round(roe * 100, 1) if roe else None,
            "D/E": round(dte / 100, 2) if dte else None,
            "RSI": round(float(rsi), 1) if pd.notna(rsi) else None,
            "Setup": setup,
            "Chart Pattern": chart_pat,
            "Candle": candle,
            "Chart": f"https://in.tradingview.com/chart/?symbol=NSE:{symbol}"
        }
    except Exception:
        return None

# ---------------------------------------------------
# 5. IPO GMP SCRAPER (PHASE 3)
# ---------------------------------------------------
@st.cache_data(ttl=1800)
def fetch_ipo_gmp_table(url):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    }
    try:
        res = requests.get(url, headers=headers, timeout=12)
        if res.status_code == 200:
            tables = pd.read_html(io.StringIO(res.text))
            if tables:
                # Sabse bada table jo IPO list dikhata ho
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

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔥 High Delivery",
    "🚀 Gainers",
    "🔻 Losers",
    "🎯 Deep & Patterns",
    "📢 IPO GMP"
])

with tab1:
    st.subheader("High Delivery & Volume Filter")
    col1, col2, col3 = st.columns(3)
    with col1:
        min_price = st.number_input("Min Price (₹)", value=50, step=10)
    with col2:
        min_deliv = st.slider("Min Delivery %", 30, 95, 60)
    with col3:
        min_vol = st.number_input("Min Volume", value=500000, step=100000)

    only_green = st.checkbox("Sirf Green (Positive %) stocks dikhayein", value=True)

    filtered = df[
        (df["CLOSE_PRICE"] >= min_price) &
        (df["DELIV_PER"] >= min_deliv) &
        (df["TTL_TRD_QNTY"] >= min_vol)
    ]
    if only_green:
        filtered = filtered[filtered["CHG_%"] > 0]

    filtered = filtered.sort_values(by="DELIV_PER", ascending=False)

    st.dataframe(
        filtered[["SYMBOL", "CLOSE_PRICE", "CHG_%", "DELIV_PER", "TTL_TRD_QNTY", "Chart"]],
        column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
        hide_index=True,
        use_container_width=True
    )

with tab2:
    st.subheader("Today's Top 25 Gainers (Min Vol 1 Lakh)")
    gainers = df[df["TTL_TRD_QNTY"] >= 100000].sort_values(by="CHG_%", ascending=False).head(25)
    st.dataframe(
        gainers[["SYMBOL", "CLOSE_PRICE", "CHG_%", "DELIV_PER", "TTL_TRD_QNTY", "Chart"]],
        column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
        hide_index=True,
        use_container_width=True
    )

with tab3:
    st.subheader("Today's Top 25 Losers (Min Vol 1 Lakh)")
    losers = df[df["TTL_TRD_QNTY"] >= 100000].sort_values(by="CHG_%", ascending=True).head(25)
    st.dataframe(
        losers[["SYMBOL", "CLOSE_PRICE", "CHG_%", "DELIV_PER", "TTL_TRD_QNTY", "Chart"]],
        column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
        hide_index=True,
        use_container_width=True
    )

with tab4:
    st.subheader("Fundamentals + Pre-Breakout + Chart & Candle Patterns")
    st.caption("Free server ko fast rakhne ke liye ek baar mein 15–25 stocks scan karein.")

    scan_mode = st.radio(
        "Scan Source chunein:",
        ["Tab 1 ke Top Delivery Stocks", "Apni Custom Watchlist"],
        horizontal=True
    )

    symbols_to_scan = []
    if scan_mode == "Tab 1 ke Top Delivery Stocks":
        max_stocks = st.slider("Kitne Top Delivery stocks scan karein?", 5, 30, 15)
        symbols_to_scan = filtered["SYMBOL"].head(max_stocks).tolist()
        st.write(f"Selected ({len(symbols_to_scan)}): `{', '.join(symbols_to_scan[:10])}{'...' if len(symbols_to_scan) > 10 else ''}`")
    else:
        custom_input = st.text_area(
            "NSE Symbols comma laga kar likhein:",
            value="HAL, BEL, GRSE, HAVELLS, KOTAKBANK, FEDERALBNK, DEEPAKNTR, NETWEB"
        )
        symbols_to_scan = [s.strip().upper() for s in custom_input.split(",") if s.strip()]

    if st.button("🔍 Run Full Deep Scan", type="primary"):
        if not symbols_to_scan:
            st.warning("Scan karne ke liye koi stock nahi mila.")
        else:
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
                st.dataframe(
                    res_df,
                    column_config={"Chart": st.column_config.LinkColumn("TradingView", display_text="Open Chart")},
                    hide_index=True,
                    use_container_width=True
                )
            else:
                st.error("Data fetch nahi ho paaya. Thodi der baad try karein.")

with tab5:
    st.subheader("📢 IPO GMP Tracker")
    st.caption("Kai sites ne GMP band kar diya hai—aap kisi bhi active IPO GMP webpage ka URL yahan daal kar live table pull kar sakte hain.")

    gmp_url = st.text_input(
        "Active IPO GMP Page URL:",
        value="https://www.investorgain.com/report/live-ipo-gmp/331/"
    )

    if st.button("🔄 Fetch Live IPO GMP"):
        with st.spinner("IPO GMP table fetch ho raha hai..."):
            gmp_df = fetch_ipo_gmp_table(gmp_url)
        if gmp_df is not None and not gmp_df.empty:
            st.dataframe(gmp_df, hide_index=True, use_container_width=True)
        else:
            st.warning("Is URL se table auto-fetch nahi ho paaya (site ne scraping block ki ho sakti hai ya layout change hua hai). Koi doosra active GMP page URL try karein.")

    st.divider()
    st.markdown("**Quick Listing Gain Calculator (Manual Check)**")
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
