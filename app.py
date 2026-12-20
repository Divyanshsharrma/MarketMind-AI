import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import feedparser
import urllib.parse

st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📈",
    layout="wide"
)

st.title("📈 MarketMind AI")
st.caption("Intelligent Stock Research & Market Analysis")

st.info(
    "MarketMind AI provides technical analysis for research purposes. "
    "Signals are not guaranteed predictions or investment advice."
)

# ---------------- INDICATORS ----------------

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/period, min_periods=period
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/period, min_periods=period
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def analyse_stock(df):
    df = df.copy()

    df["EMA20"] = df["Close"].ewm(span=20).mean()
    df["EMA50"] = df["Close"].ewm(span=50).mean()

    df["RSI"] = calculate_rsi(df["Close"])

    ema12 = df["Close"].ewm(span=12).mean()
    ema26 = df["Close"].ewm(span=26).mean()

    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9).mean()

    return df


# ---------------- NEWS ----------------

def get_news(stock):
    query = urllib.parse.quote(stock + " stock India")
    url = (
        "https://news.google.com/rss/search?q="
        + query + "&hl=en-IN&gl=IN&ceid=IN:en"
    )

    feed = feedparser.parse(url)
    return feed.entries[:8]


# ---------------- SIDEBAR ----------------

st.sidebar.header("Stock Scanner")

ticker = st.sidebar.text_input(
    "NSE Stock Symbol",
    value="RELIANCE.NS"
).strip().upper()

period = st.sidebar.selectbox(
    "Historical Data",
    ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
    index=2
)

interval = st.sidebar.selectbox(
    "Chart Interval",
    ["1d", "1wk"],
    index=0
)

analyse_button = st.sidebar.button(
    "Analyse Stock",
    type="primary"
)

st.sidebar.caption(
    "Examples: RELIANCE.NS, TCS.NS, INFY.NS, "
    "HDFCBANK.NS, SBIN.NS"
)

# ---------------- MAIN ANALYSIS ----------------

if analyse_button or "stock_data" not in st.session_state:

    if not ticker:
        st.error("Please enter a valid stock symbol.")
        st.stop()

    with st.spinner("Analysing market data..."):

        try:
            data = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False
            )

            if data.empty:
                st.error("No data found. Check the stock symbol.")
                st.stop()

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            required = ["Open", "High", "Low", "Close", "Volume"]

            if not all(col in data.columns for col in required):
                st.error("Required market data is unavailable.")
                st.stop()

            data = analyse_stock(data)
            st.session_state.stock_data = data
            st.session_state.stock_ticker = ticker

        except Exception as e:
            st.error(f"Data error: {e}")
            st.stop()

df = st.session_state.stock_data
ticker = st.session_state.stock_ticker

latest = df.iloc[-1]
previous = df.iloc[-2] if len(df) > 1 else latest

price = float(latest["Close"])
change = price - float(previous["Close"])
change_pct = (change / float(previous["Close"])) * 100

# ---------------- SIGNAL ENGINE ----------------

score = 0

if latest["Close"] > latest["EMA20"]:
    score += 1

if latest["EMA20"] > latest["EMA50"]:
    score += 1

if latest["MACD"] > latest["Signal"]:
    score += 1

if 50 < latest["RSI"] < 70:
    score += 1

if latest["RSI"] < 30:
    score += 1

if score >= 4:
    signal = "BUY"
elif score <= 1:
    signal = "SELL"
else:
    signal = "HOLD"

# ---------------- PRICE METRICS ----------------

st.subheader(f"Market Overview: {ticker}")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Current Price",
    f"₹{price:,.2f}",
    f"{change_pct:.2f}%"
)

c2.metric(
    "RSI (14)",
    f"{latest['RSI']:.2f}"
)

c3.metric(
    "EMA 20",
    f"₹{latest['EMA20']:,.2f}"
)

c4.metric(
    "EMA 50",
    f"₹{latest['EMA50']:,.2f}"
)

# ---------------- SIGNAL DISPLAY ----------------

st.subheader("MarketMind Technical Signal")

if signal == "BUY":
    st.success(f"🟢 BUY BIAS — Score: {score}/5")
elif signal == "SELL":
    st.error(f"🔴 SELL BIAS — Score: {score}/5")
else:
    st.warning(f"🟡 HOLD / NEUTRAL — Score: {score}/5")

st.caption(
    "This is a rule-based technical signal, not an AI prediction "
    "or a guarantee of future returns."
)

# ---------------- RISK LEVELS ----------------

st.subheader("Risk Management Estimates")

stop_loss = price * 0.98
target = price * 1.04

r1, r2, r3 = st.columns(3)

r1.metric("Reference Price", f"₹{price:,.2f}")
r2.metric("Illustrative Stop Loss", f"₹{stop_loss:,.2f}")
r3.metric("Illustrative Target", f"₹{target:,.2f}")

st.caption(
    "Illustrative 2% stop-loss and 4% target only. "
    "These are not personalized trade recommendations."
)

# ---------------- CHART ----------------

st.subheader("Technical Chart")

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.70, 0.30]
)

fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price"
    ),
    row=1,
    col=1
)

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EMA20"],
        name="EMA 20"
    ),
    row=1,
    col=1
)

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EMA50"],
        name="EMA 50"
    ),
    row=1,
    col=1
)

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["RSI"],
        name="RSI"
    ),
    row=2,
    col=1
)

fig.add_hline(
    y=70,
    line_dash="dash",
    row=2,
    col=1
)

fig.add_hline(
    y=30,
    line_dash="dash",
    row=2,
    col=1
)

fig.update_layout(
    height=650,
    xaxis_rangeslider_visible=False,
    template="plotly_dark"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------- MACD ----------------

st.subheader("MACD Analysis")

st.line_chart(
    df[["MACD", "Signal"]].tail(100)
)

# ---------------- NEWS ----------------

st.subheader("Latest Stock News")

with st.spinner("Fetching news..."):
    try:
        news = get_news(ticker.replace(".NS", ""))

        if news:
            for item in news:
                st.markdown(f"**[{item.title}]({item.link})**")
                if hasattr(item, "published"):
                    st.caption(item.published)
        else:
            st.write("No news headlines available.")

    except Exception:
        st.warning("News feed is temporarily unavailable.")

# ---------------- DATA ----------------

with st.expander("View Historical Market Data"):
    st.dataframe(
        df.tail(30).sort_index(ascending=False),
        use_container_width=True
    )

st.divider()

st.caption(
    "MarketMind AI | Research Prototype | "
    "Market data may be delayed or incomplete. "
    "Verify data before making financial decisions."
)
