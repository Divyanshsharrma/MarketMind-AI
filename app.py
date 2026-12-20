import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

st.set_page_config(
    page_title="MarketMind AI Scanner",
    page_icon="📈",
    layout="wide"
)

st.title("📈 MarketMind AI")
st.subheader("NSE + BSE | Swing Trading Intelligence")
st.caption("Automatic stock discovery • Technical scoring • Risk management")

st.info(
    "Research prototype only. Signals are rule-based candidates, "
    "not guaranteed profitable recommendations."
)

# ---------------- CONFIGURATION ----------------

FALLBACK_STOCKS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "SBIN.NS", "ITC.NS", "LT.NS",
    "AXISBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS",
    "TATAMOTORS.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "NTPC.NS", "POWERGRID.NS", "BEL.NS",
    "TRENT.NS", "ADANIPORTS.NS", "BAJFINANCE.NS",
    "WIPRO.NS", "HINDALCO.NS", "ULTRACEMCO.NS",
    "ONGC.NS", "COALINDIA.NS", "JSWSTEEL.NS",
    "TATASTEEL.NS", "TECHM.NS", "ASIANPAINT.NS"
]

# ---------------- DISCOVER STOCKS ----------------

@st.cache_data(ttl=3600, show_spinner=False)
def discover_stocks():
    symbols = set()

    try:
        query = yf.EquityQuery(
            "eq", ["region", "in"]
        )

        for offset in range(0, 2000, 250):
            result = yf.screen(
                query,
                offset=offset,
                size=250,
                sortField="ticker",
                sortAsc=True
            )

            quotes = result.get("quotes", [])

            if not quotes:
                break

            for item in quotes:
                symbol = item.get("symbol", "")

                if symbol.endswith(".NS") or symbol.endswith(".BO"):
                    symbols.add(symbol)

            total = result.get("total", 0)

            if offset + len(quotes) >= total:
                break

    except Exception:
        pass

    if not symbols:
        symbols = set(FALLBACK_STOCKS)

    return sorted(symbols)


# ---------------- TECHNICAL ANALYSIS ----------------

def calculate_indicators(df):
    df = df.copy()

    df["EMA20"] = df["Close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50, adjust=False
    ).mean()

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(
        span=12, adjust=False
    ).mean()

    ema26 = df["Close"].ewm(
        span=26, adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    previous_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()
    df["AVG_VOLUME"] = df["Volume"].rolling(20).mean()

    df["HIGH20"] = df["High"].rolling(20).max().shift(1)

    return df


# ---------------- ANALYSE ONE STOCK ----------------

def analyse_one(symbol):
    try:
        df = yf.download(
            symbol,
            period="9mo",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if df.empty or len(df) < 60:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        needed = ["Open", "High", "Low", "Close", "Volume"]

        if not all(col in df.columns for col in needed):
            return None

        df = calculate_indicators(df)

        last = df.iloc[-1]
        prev = df.iloc[-2]

        price = float(last["Close"])
        ema20 = float(last["EMA20"])
        ema50 = float(last["EMA50"])
        rsi = float(last["RSI"])
        macd = float(last["MACD"])
        macd_signal = float(last["MACD_SIGNAL"])
        atr = float(last["ATR"])

        if not all(np.isfinite(x) for x in [
            price, ema20, ema50, rsi, macd,
            macd_signal, atr
        ]):
            return None

        score = 0
        reasons = []

        if price > ema20:
            score += 1
            reasons.append("Price above EMA20")

        if ema20 > ema50:
            score += 1
            reasons.append("EMA20 above EMA50")

        if macd > macd_signal:
            score += 1
            reasons.append("Positive MACD crossover")

        if 50 <= rsi <= 68:
            score += 1
            reasons.append("Healthy RSI zone")

        if price > float(last["HIGH20"]):
            score += 1
            reasons.append("20-day breakout")

        volume = float(last["Volume"])
        avg_volume = float(last["AVG_VOLUME"])

        if avg_volume > 0 and volume > avg_volume * 1.2:
            score += 1
            reasons.append("Volume confirmation")

        # Volatility-based illustrative risk levels
        entry_low = price * 0.995
        entry_high = price * 1.005

        stop = price - (1.5 * atr)
        risk = price - stop

        target1 = price + (2 * risk)
        target2 = price + (3 * risk)

        if score >= 5 and price > ema20 > ema50:
            signal = "BUY CANDIDATE"
        elif price < ema50 and macd < macd_signal:
            signal = "EXIT WATCH"
        elif score >= 3:
            signal = "WAIT"
        else:
            signal = "AVOID"

        return {
            "Stock": symbol,
            "Price": round(price, 2),
            "Signal": signal,
            "Score": score,
            "RSI": round(rsi, 1),
            "Entry Low": round(entry_low, 2),
            "Entry High": round(entry_high, 2),
            "Stop Loss": round(stop, 2),
            "Target 1": round(target1, 2),
            "Target 2": round(target2, 2),
            "Reasons": ", ".join(reasons),
            "Date": str(df.index[-1].date())
        }

    except Exception:
        return None


# ---------------- SIDEBAR ----------------

st.sidebar.header("Scanner Settings")

scan_limit = st.sidebar.selectbox(
    "Maximum stocks to analyse",
    [25, 50, 100, 200],
    index=1
)

refresh = st.sidebar.button(
    "🔄 Scan Market Now",
    type="primary"
)

st.sidebar.caption(
    "Daily candles | Swing trading | 2–20 sessions"
)

# ---------------- SCAN ----------------

if refresh or "scan_results" not in st.session_state:

    with st.spinner("Discovering Indian stocks..."):
        universe = discover_stocks()

    st.write(f"Discovered symbols: **{len(universe)}**")

    selected = universe[:scan_limit]

    progress = st.progress(0)
    status = st.empty()

    results = []

    with ThreadPoolExecutor(max_workers=6) as executor:

        futures = {
            executor.submit(analyse_one, symbol): symbol
            for symbol in selected
        }

        total = len(futures)

        for i, future in enumerate(as_completed(futures)):
            result = future.result()

            if result:
                results.append(result)

            progress.progress((i + 1) / total)

            status.write(
                f"Analysed {i + 1} of {total} stocks..."
            )

    if results:
        result_df = pd.DataFrame(results)

        result_df = result_df.sort_values(
            ["Score", "RSI"],
            ascending=[False, True]
        )

        st.session_state.scan_results = result_df
        st.session_state.scan_date = datetime.now().strftime(
            "%d %b %Y, %I:%M %p"
        )

    else:
        st.error(
            "No stock data received. Data provider may be "
            "temporarily unavailable. Try again later."
        )
        st.stop()


# ---------------- RESULTS ----------------

if "scan_results" in st.session_state:

    result_df = st.session_state.scan_results

    st.caption(
        "Last scan: " + st.session_state.scan_date
    )

    buys = result_df[
        result_df["Signal"] == "BUY CANDIDATE"
    ]

    waits = result_df[
        result_df["Signal"] == "WAIT"
    ]

    exits = result_df[
        result_df["Signal"] == "EXIT WATCH"
    ]

    avoids = result_df[
        result_df["Signal"] == "AVOID"
    ]

    a, b, c, d = st.columns(4)

    a.metric("Buy Candidates", len(buys))
    b.metric("Wait", len(waits))
    c.metric("Exit Watch", len(exits))
    d.metric("Avoid", len(avoids))

    st.divider()

    st.subheader("⭐ Top Swing Opportunities")

    if buys.empty:
        st.warning(
            "No strong BUY candidates found in this scan. "
            "Do not force a trade. Wait for better setups."
        )
    else:
        for _, row in buys.head(10).iterrows():

            with st.container(border=True):

                st.markdown(
                    f"### 🟢 {row['Stock']}"
                )

                x1, x2, x3 = st.columns(3)

                x1.metric(
                    "Current Price",
                    f"₹{row['Price']:,.2f}"
                )

                x2.metric(
                    "Entry Zone",
                    f"₹{row['Entry Low']:,.2f} – "
                    f"₹{row['Entry High']:,.2f}"
                )

                x3.metric(
                    "Technical Score",
                    f"{row['Score']}/6"
                )

                y1, y2, y3 = st.columns(3)

                y1.metric(
                    "Stop Loss",
                    f"₹{row['Stop Loss']:,.2f}"
                )

                y2.metric(
                    "Target 1",
                    f"₹{row['Target 1']:,.2f}"
                )

                y3.metric(
                    "Target 2",
                    f"₹{row['Target 2']:,.2f}"
                )

                st.caption(
                    "Why shortlisted: " + row["Reasons"]
                )

    st.divider()

    st.subheader("📋 Complete Scanner Results")

    filter_signal = st.selectbox(
        "Filter stocks",
        [
            "ALL",
            "BUY CANDIDATE",
            "WAIT",
            "EXIT WATCH",
            "AVOID"
        ]
    )

    display_df = result_df.copy()

    if filter_signal != "ALL":
        display_df = display_df[
            display_df["Signal"] == filter_signal
        ]

    columns_to_show = [
        "Stock", "Price", "Signal", "Score",
        "RSI", "Entry Low", "Entry High",
        "Stop Loss", "Target 1", "Target 2"
    ]

    st.dataframe(
        display_df[columns_to_show],
        use_container_width=True,
        hide_index=True
    )

    csv = result_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download scan results",
        data=csv,
        file_name="marketmind_swing_scan.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("🔍 Explain a Stock")

    selected_stock = st.selectbox(
        "Choose a stock",
        result_df["Stock"].tolist()
    )

    detail = result_df[
        result_df["Stock"] == selected_stock
    ].iloc[0]

    st.write("**Signal:**", detail["Signal"])
    st.write("**Technical score:**", detail["Score"], "/6")
    st.write("**RSI:**", detail["RSI"])
    st.write("**Reason:**", detail["Reasons"])
    st.write("**Data date:**", detail["Date"])

st.divider()

st.warning(
    "Important: This is an experimental research scanner. "
    "It does not analyse every security guaranteedly. "
    "Yahoo Finance coverage, delays, missing symbols and "
    "rate limits may affect results. Entry, stop-loss and "
    "targets are formula-based estimates, not guaranteed "
    "future prices. Paper-test before risking real money."
)

st.caption(
    "MarketMind AI | Swing Scanner | NSE + BSE discovery"
)
