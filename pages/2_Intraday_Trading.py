
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

# =====================================================
# MARKETMIND AI - INTRADAY V2
# Fresh completed candles only
# =====================================================

st.set_page_config(
    page_title="MarketMind AI | Intraday",
    page_icon="⚡",
    layout="wide"
)

IST = ZoneInfo("Asia/Kolkata")

st.title("⚡ MarketMind AI – Intraday")
st.subheader("NSE + BSE | Intraday Trading Intelligence")

st.caption(
    "VWAP • EMA 9/21 • RSI • Volume Spike • "
    "Opening Range Breakout • Risk Management"
)

st.info(
    "Research and paper-trading tool. Yahoo Finance data may be "
    "delayed or incomplete. Signals are not guaranteed."
)

# =====================================================
# STOCK UNIVERSE
# =====================================================

STOCKS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "INFY.NS", "TCS.NS", "ITC.NS",
    "AXISBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS",
    "TATAMOTORS.NS", "MARUTI.NS", "BAJFINANCE.NS",
    "LT.NS", "TITAN.NS", "SUNPHARMA.NS",
    "BEL.NS", "HAL.NS", "TRENT.NS", "NTPC.NS",
    "POWERGRID.NS", "ONGC.NS", "COALINDIA.NS",
    "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS",
    "WIPRO.NS", "HCLTECH.NS", "TECHM.NS",
    "DLF.NS", "IRCTC.NS", "JIOFIN.NS",
    "PAYTM.NS", "PFC.NS", "RECLTD.NS",
    "BHEL.NS", "RVNL.NS", "IRFC.NS",
    "CANBK.NS", "PNB.NS", "BANKBARODA.NS",
    "FEDERALBNK.NS", "IDFCFIRSTB.NS",
    "CIPLA.NS", "DRREDDY.NS", "LUPIN.NS",
    "DIXON.NS", "VOLTAS.NS", "HAVELLS.NS",
    "M&M.NS"
]

# =====================================================
# MARKET STATUS
# =====================================================

def is_market_open():

    now = datetime.now(IST)

    if now.weekday() >= 5:
        return False

    start = now.replace(
        hour=9, minute=15, second=0, microsecond=0
    )

    end = now.replace(
        hour=15, minute=30, second=0, microsecond=0
    )

    return start <= now <= end


# =====================================================
# INDICATORS
# =====================================================

def calculate_indicators(df, interval):

    df = df.copy()

    df["EMA9"] = df["Close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = df["Close"].ewm(
        span=21, adjust=False
    ).mean()

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    typical = (
        df["High"] + df["Low"] + df["Close"]
    ) / 3

    # Daily VWAP reset
    trading_day = df.index.date

    price_volume = typical * df["Volume"]

    cumulative_pv = price_volume.groupby(
        trading_day
    ).cumsum()

    cumulative_volume = df["Volume"].groupby(
        trading_day
    ).cumsum()

    df["VWAP"] = (
        cumulative_pv / cumulative_volume.replace(0, np.nan)
    )

    # ATR
    previous_close = df["Close"].shift(1)

    true_range = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = true_range.rolling(14).mean()

    # Previous 20-candle average volume
    df["AVG_VOLUME"] = (
        df["Volume"].rolling(20).mean().shift(1)
    )

    now = datetime.now(IST)

    # Only today's candles
    today = df[
        df.index.date == now.date()
    ].copy()

    if today.empty:
        return None

    interval_minutes = 5 if interval == "5m" else 15

    # Ignore incomplete candle
    candle_end = (
        today.index + pd.Timedelta(minutes=interval_minutes)
    )

    today = today[
        candle_end <= now
    ].copy()

    if today.empty:
        return None

    # Reject stale candles
    last_candle_end = (
        today.index[-1]
        + pd.Timedelta(minutes=interval_minutes)
    )

    age_minutes = (
        now - last_candle_end
    ).total_seconds() / 60

    if age_minutes > interval_minutes + 3:
        return None

    # Opening Range Breakout: first 30 minutes
    opening_bars = 6 if interval == "5m" else 2

    # Need at least one candle after opening range
    if len(today) <= opening_bars:
        return None

    opening = today.iloc[:opening_bars]

    orb_high = float(opening["High"].max())
    orb_low = float(opening["Low"].min())

    last = today.iloc[-1]

    return last, orb_high, orb_low, today


# =====================================================
# ANALYSE STOCK
# =====================================================

def analyse_stock(symbol, interval):

    try:

        df = yf.download(
            symbol,
            period="5d",
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if df.empty or len(df) < 40:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = [
            "Open", "High", "Low", "Close", "Volume"
        ]

        if not all(
            column in df.columns for column in required
        ):
            return None

        # Normalize timestamps to Indian time
        if df.index.tz is None:
            df.index = df.index.tz_localize(IST)
        else:
            df.index = df.index.tz_convert(IST)

        df = calculate_indicators(df, interval)

        if df is None:
            return None

        last, orb_high, orb_low, today = df

        price = float(last["Close"])
        ema9 = float(last["EMA9"])
        ema21 = float(last["EMA21"])
        rsi = float(last["RSI"])
        vwap = float(last["VWAP"])
        atr = float(last["ATR"])
        volume = float(last["Volume"])
        avg_volume = float(last["AVG_VOLUME"])

        values = [
            price, ema9, ema21, rsi,
            vwap, atr, avg_volume
        ]

        if not all(np.isfinite(x) for x in values):
            return None

        if price <= 0 or atr <= 0 or avg_volume <= 0:
            return None

        volume_ratio = volume / avg_volume

        # BUY CONDITIONS
        bullish = (
            price > vwap
            and ema9 > ema21
            and 52 <= rsi <= 72
            and volume_ratio >= 1.3
            and price > orb_high
        )

        # SELL CONDITIONS
        bearish = (
            price < vwap
            and ema9 < ema21
            and 28 <= rsi <= 48
            and volume_ratio >= 1.3
            and price < orb_low
        )

        if bullish:

            signal = "BUY"

            stop = price - (1.2 * atr)
            risk = price - stop

            target1 = price + (1.5 * risk)
            target2 = price + (2 * risk)

        elif bearish:

            signal = "SELL"

            stop = price + (1.2 * atr)
            risk = stop - price

            target1 = price - (1.5 * risk)
            target2 = price - (2 * risk)

        else:

            signal = "WAIT"

            stop = np.nan
            target1 = np.nan
            target2 = np.nan

        return {
            "Stock": symbol,
            "Price": round(price, 2),
            "Signal": signal,
            "RSI": round(rsi, 1),
            "VWAP": round(vwap, 2),
            "EMA9": round(ema9, 2),
            "EMA21": round(ema21, 2),
            "Volume Ratio": round(volume_ratio, 2),
            "ORB High": round(orb_high, 2),
            "ORB Low": round(orb_low, 2),
            "Stop Loss": round(stop, 2),
            "Target 1": round(target1, 2),
            "Target 2": round(target2, 2),
            "Data Time": str(today.index[-1])
        }

    except Exception:
        return None


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.header("Intraday Settings")

interval = st.sidebar.selectbox(
    "Candle timeframe",
    ["5m", "15m"]
)

scan_limit = st.sidebar.selectbox(
    "Stocks to scan",
    [10, 20, 30, 50],
    index=1
)

capital = st.sidebar.number_input(
    "Trading capital (₹)",
    min_value=1000,
    value=100000,
    step=5000
)

risk_percent = st.sidebar.slider(
    "Maximum risk per trade (%)",
    0.25,
    2.0,
    0.5,
    0.25
)

scan_button = st.sidebar.button(
    "⚡ Scan Intraday Market",
    type="primary"
)

st.sidebar.caption("Market hours: 9:15 AM – 3:30 PM IST")
st.sidebar.caption("Opening range: First 30 minutes")
st.sidebar.caption("Data source: Yahoo Finance")


# =====================================================
# MARKET STATUS DISPLAY
# =====================================================

now = datetime.now(IST)

if is_market_open():

    st.success(
        f"MARKET SESSION OPEN | {now.strftime('%d %b %Y, %I:%M:%S %p IST')}"
    )

else:

    st.warning(
        f"MARKET CLOSED | Current time: "
        f"{now.strftime('%d %b %Y, %I:%M %p IST')}"
    )


# =====================================================
# RUN SCANNER
# =====================================================

if not is_market_open():

    st.session_state.intraday_results = pd.DataFrame()

    st.info(
        "Fresh intraday analysis is available only during "
        "market hours. On market holidays, no fresh signals "
        "will be generated."
    )

elif scan_button or "intraday_results" not in st.session_state:

    selected_stocks = STOCKS[:scan_limit]

    results = []

    progress = st.progress(0)
    status = st.empty()

    with st.spinner("Checking today's fresh intraday candles..."):

        with ThreadPoolExecutor(max_workers=4) as executor:

            jobs = {
                executor.submit(
                    analyse_stock,
                    symbol,
                    interval
                ): symbol
                for symbol in selected_stocks
            }

            total = len(jobs)

            for i, future in enumerate(as_completed(jobs)):

                try:
                    result = future.result()

                    if result:
                        results.append(result)

                except Exception:
                    pass

                progress.progress((i + 1) / total)

                status.write(
                    f"Processed {i + 1}/{total} stocks..."
                )

    if results:

        result_df = pd.DataFrame(results)

        result_df["Signal Rank"] = (
            result_df["Signal"].map({
                "BUY": 0,
                "SELL": 1,
                "WAIT": 2
            })
        )

        result_df = result_df.sort_values(
            ["Signal Rank", "Volume Ratio"],
            ascending=[True, False]
        )

        st.session_state.intraday_results = result_df

        st.session_state.intraday_scan_time = (
            datetime.now(IST).strftime(
                "%d %b %Y, %I:%M:%S %p"
            )
        )

    else:

        st.session_state.intraday_results = pd.DataFrame()

        st.warning(
            "No fresh completed candles found. "
            "Possible reasons: market holiday, opening range "
            "not completed, delayed data or provider unavailable."
        )


# =====================================================
# DISPLAY RESULTS
# =====================================================

if is_market_open() and "intraday_results" in st.session_state:

    result_df = st.session_state.intraday_results

    if result_df.empty:

        st.warning(
            "No stocks passed the fresh-data validation. "
            "Try scanning again after new candles are available."
        )

    else:

        st.caption(
            "Last scan: "
            + st.session_state.intraday_scan_time
        )

        st.success(
            "Only today's completed candles passed freshness validation."
        )

        buys = result_df[
            result_df["Signal"] == "BUY"
        ]

        sells = result_df[
            result_df["Signal"] == "SELL"
        ]

        waits = result_df[
            result_df["Signal"] == "WAIT"
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Stocks Analysed",
            len(result_df)
        )

        c2.metric(
            "BUY Signals",
            len(buys)
        )

        c3.metric(
            "SELL Signals",
            len(sells)
        )

        st.divider()

        # TOP OPPORTUNITIES

        st.subheader("⚡ Intraday Opportunities")

        opportunities = pd.concat(
            [buys, sells],
            ignore_index=True
        )

        if opportunities.empty:

            st.info(
                "No confirmed intraday setup. "
                "Wait for a better opportunity."
            )

        else:

            for _, row in opportunities.iterrows():

                with st.container(border=True):

                    emoji = (
                        "🟢"
                        if row["Signal"] == "BUY"
                        else "🔴"
                    )

                    st.markdown(
                        f"### {emoji} {row['Stock']} – {row['Signal']}"
                    )

                    a, b, c = st.columns(3)

                    a.metric(
                        "Price",
                        f"₹{row['Price']:,.2f}"
                    )

                    b.metric(
                        "RSI",
                        row["RSI"]
                    )

                    c.metric(
                        "Volume Ratio",
                        f"{row['Volume Ratio']}x"
                    )

                    d, e, f = st.columns(3)

                    d.metric(
                        "Stop Loss",
                        f"₹{row['Stop Loss']:,.2f}"
                    )

                    e.metric(
                        "Target 1",
                        f"₹{row['Target 1']:,.2f}"
                    )

                    f.metric(
                        "Target 2",
                        f"₹{row['Target 2']:,.2f}"
                    )

                    st.caption(
                        f"VWAP ₹{row['VWAP']} | "
                        f"EMA9 ₹{row['EMA9']} | "
                        f"EMA21 ₹{row['EMA21']}"
                    )

                    st.caption(
                        f"Opening Range: ₹{row['ORB Low']} – "
                        f"₹{row['ORB High']}"
                    )

                    st.caption(
                        f"Latest candle: {row['Data Time']}"
                    )

        # COMPLETE TABLE

        st.divider()

        st.subheader("📊 Complete Intraday Scanner")

        filter_signal = st.selectbox(
            "Filter signals",
            ["ALL", "BUY", "SELL", "WAIT"]
        )

        display_df = result_df.copy()

        if filter_signal != "ALL":

            display_df = display_df[
                display_df["Signal"] == filter_signal
            ]

        st.dataframe(
            display_df.drop(
                columns=["Signal Rank"]
            ),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Intraday CSV",

            data=result_df.drop(
                columns=["Signal Rank"]
            ).to_csv(index=False).encode("utf-8"),

            file_name="marketmind_intraday.csv",

            mime="text/csv"
        )

        # =================================================
        # POSITION SIZE CALCULATOR
        # =================================================

        st.divider()

        st.subheader("🧮 Position Size Calculator")

        selected_stock = st.selectbox(
            "Select stock",
            result_df["Stock"].tolist()
        )

        selected_row = result_df[
            result_df["Stock"] == selected_stock
        ].iloc[0]

        if selected_row["Signal"] in ["BUY", "SELL"]:

            entry = float(selected_row["Price"])

            stop = float(selected_row["Stop Loss"])

            risk_amount = (
                capital * risk_percent / 100
            )

            risk_per_share = abs(entry - stop)

            if risk_per_share > 0:

                risk_quantity = int(
                    risk_amount / risk_per_share
                )

                capital_quantity = int(
                    capital / entry
                )

                quantity = min(
                    risk_quantity,
                    capital_quantity
                )

                st.metric(
                    "Maximum estimated quantity",
                    f"{quantity} shares"
                )

                st.metric(
                    "Estimated capital required",
                    f"₹{quantity * entry:,.2f}"
                )

                st.metric(
                    "Estimated planned risk",
                    f"₹{quantity * risk_per_share:,.2f}"
                )

                st.caption(
                    "Quantity is capped by available capital. "
                    "Actual losses may exceed planned risk due to gaps "
                    "and slippage."
                )

        else:

            st.info(
                "No BUY/SELL signal for this stock. "
                "Position size is not calculated."
            )


# =====================================================
# DISCLAIMER
# =====================================================

st.divider()

st.warning(
    "MarketMind AI Intraday is an experimental research scanner. "
    "Yahoo Finance intraday data is not a guaranteed live exchange feed. "
    "The scanner rejects old candles, but provider delays can still occur. "
    "Exchange holidays and special sessions may require manual verification. "
    "Indicators and targets are estimates, not trading instructions. "
    "Brokerage, taxes, slippage, gaps and circuit limits are not included. "
    "Paper-test before risking real money."
)

st.caption(
    "MarketMind AI | Intraday Edition V2 | Fresh Candle Validation"
)
