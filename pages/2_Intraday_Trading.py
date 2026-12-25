
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(
    page_title="MarketMind AI | Intraday",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ MarketMind AI – Intraday")
st.subheader("NSE + BSE | Intraday Trading Intelligence")
st.info(
    "Research and paper-trading tool. Yahoo Finance intraday data "
    "may be delayed or incomplete. Signals are not guaranteed."
)

IST = ZoneInfo("Asia/Kolkata")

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
        alpha=1/14, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    typical = (
        df["High"] + df["Low"] + df["Close"]
    ) / 3

    # VWAP resets at the start of each trading day.
    day = df.index.date
    pv = typical * df["Volume"]

    df["VWAP"] = (
        pv.groupby(day).cumsum()
        / df["Volume"].groupby(day).cumsum().replace(0, np.nan)
    )

    prev_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()

    df["AVG_VOLUME"] = (
        df["Volume"].rolling(20).mean().shift(1)
    )

    # Opening range: first 30 minutes.
    bars = 6 if interval == "5m" else 2

    df["TradeDate"] = df.index.date
    latest_day = df["TradeDate"].iloc[-1]

    today = df[df["TradeDate"] == latest_day].copy()

    if len(today) <= bars:
        return None

    opening = today.iloc[:bars]

    orb_high = float(opening["High"].max())
    orb_low = float(opening["Low"].min())

    last = today.iloc[-1]

    return last, orb_high, orb_low, today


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

        required = ["Open", "High", "Low", "Close", "Volume"]

        if not all(c in df.columns for c in required):
            return None

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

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

        bullish = (
            price > vwap
            and ema9 > ema21
            and 52 <= rsi <= 72
            and volume_ratio >= 1.3
            and price > orb_high
        )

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


# ---------------- SIDEBAR ----------------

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
    0.25, 2.0, 1.0, 0.25
)

scan_button = st.sidebar.button(
    "⚡ Scan Intraday Market",
    type="primary"
)

st.sidebar.caption("Intraday research | NSE/BSE")
st.sidebar.caption("Signals use VWAP, EMA, RSI, volume and ORB.")


# ---------------- SCANNER ----------------

if scan_button or "intraday_results" not in st.session_state:

    selected = STOCKS[:scan_limit]
    results = []

    progress = st.progress(0)
    status = st.empty()

    with st.spinner("Scanning intraday candles..."):

        with ThreadPoolExecutor(max_workers=4) as executor:

            jobs = {
                executor.submit(
                    analyse_stock, symbol, interval
                ): symbol
                for symbol in selected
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
                    f"Processed {i + 1}/{total} stocks"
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
            datetime.now(IST).strftime("%d %b %Y, %I:%M %p")
        )

    else:
        st.session_state.intraday_results = pd.DataFrame()


# ---------------- RESULTS ----------------

if "intraday_results" in st.session_state:

    result_df = st.session_state.intraday_results

    if result_df.empty:
        st.error(
            "No intraday data received. Try again during market "
            "hours or check data-provider availability."
        )

    else:
        st.caption(
            "Last scan: " + st.session_state.intraday_scan_time
        )

        buys = result_df[result_df["Signal"] == "BUY"]
        sells = result_df[result_df["Signal"] == "SELL"]
        waits = result_df[result_df["Signal"] == "WAIT"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Stocks Analysed", len(result_df))
        c2.metric("BUY Signals", len(buys))
        c3.metric("SELL Signals", len(sells))

        st.divider()
        st.subheader("⚡ Intraday Opportunities")

        if buys.empty and sells.empty:
            st.info("No confirmed intraday setup. Wait for confirmation.")

        for _, row in pd.concat(
            [buys, sells]
        ).iterrows():

            with st.container(border=True):
                st.markdown(
                    f"### {'🟢' if row['Signal'] == 'BUY' else '🔴'} "
                    f"{row['Stock']} – {row['Signal']}"
                )

                a, b, c = st.columns(3)
                a.metric("Price", f"₹{row['Price']:,.2f}")
                b.metric("RSI", row["RSI"])
                c.metric("Volume Ratio", f"{row['Volume Ratio']}x")

                d, e, f = st.columns(3)
                d.metric("Stop Loss", f"₹{row['Stop Loss']:,.2f}")
                e.metric("Target 1", f"₹{row['Target 1']:,.2f}")
                f.metric("Target 2", f"₹{row['Target 2']:,.2f}")

                st.caption(
                    f"VWAP ₹{row['VWAP']} | "
                    f"EMA9 ₹{row['EMA9']} | EMA21 ₹{row['EMA21']}"
                )

                st.caption(
                    f"Opening range: ₹{row['ORB Low']} – "
                    f"₹{row['ORB High']}"
                )

        st.divider()
        st.subheader("📊 Complete Intraday Scanner")

        st.dataframe(
            result_df.drop(columns=["Signal Rank"]),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Intraday Scan CSV",
            result_df.drop(
                columns=["Signal Rank"]
            ).to_csv(index=False).encode("utf-8"),
            file_name="marketmind_intraday.csv",
            mime="text/csv"
        )

        # ---------------- POSITION SIZING ----------------

        st.divider()
        st.subheader("🧮 Intraday Position Size Calculator")

        selected = st.selectbox(
            "Select stock",
            result_df["Stock"].tolist()
        )

        selected_row = result_df[
            result_df["Stock"] == selected
        ].iloc[0]

        if selected_row["Signal"] in ["BUY", "SELL"]:

            entry = float(selected_row["Price"])
            stop = float(selected_row["Stop Loss"])

            risk_amount = capital * risk_percent / 100
            risk_per_share = abs(entry - stop)

            quantity = (
                int(risk_amount / risk_per_share)
                if risk_per_share > 0 else 0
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
                "Maximum planned risk",
                f"₹{quantity * risk_per_share:,.2f}"
            )

        else:
            st.info(
                "Selected stock has no confirmed BUY/SELL setup. "
                "Position size is not calculated."
            )

st.divider()

st.warning(
    "This scanner uses Yahoo Finance intraday data, which may be "
    "delayed, incomplete or unavailable. ORB and indicator signals "
    "are estimates, not executable orders. Brokerage, taxes, slippage, "
    "gaps and circuit limits are not included. No automatic trading "
    "is performed. Validate with paper trading before using real capital."
)

st.caption("MarketMind AI | Intraday Edition V1")
