import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import feedparser
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

# ================= APP CONFIG =================

st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📈",
    layout="wide"
)

st.title("📈 MarketMind AI")
st.subheader("NSE + BSE | Swing Trading Intelligence")
st.caption("Technical Analysis • News Impact • Company Results • Risk Management")

st.info(
    "Research tool only. Signals and sentiment are estimates, "
    "not guaranteed predictions or investment advice."
)

# ================= STOCK DISCOVERY =================

FALLBACK_STOCKS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "SBIN.NS", "ITC.NS", "LT.NS",
    "AXISBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS",
    "TATAMOTORS.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "NTPC.NS", "POWERGRID.NS", "BEL.NS",
    "TRENT.NS", "ADANIPORTS.NS", "BAJFINANCE.NS",
    "WIPRO.NS", "HINDALCO.NS", "ULTRACEMCO.NS",
    "ONGC.NS", "COALINDIA.NS", "JSWSTEEL.NS",
    "TATASTEEL.NS", "TECHM.NS", "ASIANPAINT.NS",
    "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS",
    "LAURUSLABS.NS", "APOLLOHOSP.NS", "MAXHEALTH.NS",
    "INDUSINDBK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS",
    "PNB.NS", "BANKBARODA.NS", "CANBK.NS",
    "DLF.NS", "GODREJPROP.NS", "OBEROIRLTY.NS",
    "POLICYBZR.NS", "PAYTM.NS", "ZOMATO.NS",
    "JIOFIN.NS", "IRCTC.NS", "IOC.NS", "BPCL.NS",
    "HINDPETRO.NS", "GRASIM.NS", "SHREECEM.NS",
    "AMBUJACEM.NS", "ACC.NS", "PIDILITIND.NS",
    "HAVELLS.NS", "VOLTAS.NS", "DIXON.NS",
    "TRENT.NS", "DMART.NS", "NYKAA.NS",
    "M&M.NS", "EICHERMOT.NS", "HEROMOTOCO.NS",
    "BAJAJ-AUTO.NS", "TVSMOTOR.NS", "ASHOKLEY.NS",
    "BHEL.NS", "HAL.NS", "BDL.NS", "MAZDOCK.NS",
    "RVNL.NS", "IRFC.NS", "RECLTD.NS", "PFC.NS",
    "SAIL.NS", "NMDC.NS", "VEDL.NS", "HINDZINC.NS",
    "COFORGE.NS", "PERSISTENT.NS", "MPHASIS.NS",
    "LTIM.NS", "HCLTECH.NS", "TECHM.NS",
    "MUTHOOTFIN.NS", "CHOLAFIN.NS", "SHRIRAMFIN.NS",
    "MANAPPURAM.NS", "BANDHANBNK.NS", "AUBANK.NS",
    "BIOCON.NS", "ALKEM.NS", "TORNTPHARM.NS",
    "LUPIN.NS", "AUROPHARMA.NS", "GLENMARK.NS",
    "YESBANK.NS", "IDBI.NS", "RBLBANK.NS",
    "INDHOTEL.NS", "IRCON.NS", "CONCOR.NS",
    "GAIL.NS", "PETRONET.NS", "IGL.NS",
    "MGL.NS", "CUMMINSIND.NS", "ABB.NS",
    "SIEMENS.NS", "BOSCHLTD.NS", "IOC.NS"
]


@st.cache_data(ttl=3600, show_spinner=False)
def discover_stocks():
    symbols = set()

    try:
        query = yf.EquityQuery("eq", ["region", "in"])

        for offset in range(0, 2500, 250):
            data = yf.screen(
                query,
                offset=offset,
                size=250,
                sortField="ticker",
                sortAsc=True
            )

            quotes = data.get("quotes", [])

            if not quotes:
                break

            for item in quotes:
                symbol = item.get("symbol", "")

                if symbol.endswith(".NS") or symbol.endswith(".BO"):
                    symbols.add(symbol)

            total = data.get("total", 0)

            if offset + len(quotes) >= total:
                break

    except Exception:
        pass

    if not symbols:
        symbols = set(FALLBACK_STOCKS)

    return sorted(symbols)


# ================= TECHNICAL INDICATORS =================

def calculate_indicators(df):
    df = df.copy()

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()

    prev_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()
    df["AVG_VOLUME"] = df["Volume"].rolling(20).mean()
    df["HIGH20"] = df["High"].rolling(20).max().shift(1)

    return df


# ================= ANALYSE STOCK =================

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

        required = ["Open", "High", "Low", "Close", "Volume"]

        if not all(c in df.columns for c in required):
            return None

        df = calculate_indicators(df)
        last = df.iloc[-1]

        price = float(last["Close"])
        ema20 = float(last["EMA20"])
        ema50 = float(last["EMA50"])
        rsi = float(last["RSI"])
        macd = float(last["MACD"])
        macd_signal = float(last["MACD_SIGNAL"])
        atr = float(last["ATR"])

        values = [price, ema20, ema50, rsi, macd, macd_signal, atr]

        if not all(np.isfinite(x) for x in values) or atr <= 0:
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
            reasons.append("Positive MACD")

        if 50 <= rsi <= 68:
            score += 1
            reasons.append("Healthy RSI")

        if price > float(last["HIGH20"]):
            score += 1
            reasons.append("20-day breakout")

        volume = float(last["Volume"])
        avg_volume = float(last["AVG_VOLUME"])

        if np.isfinite(avg_volume) and avg_volume > 0:
            if volume > avg_volume * 1.2:
                score += 1
                reasons.append("Volume confirmation")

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
            "Entry Low": round(price * 0.995, 2),
            "Entry High": round(price * 1.005, 2),
            "Stop Loss": round(stop, 2),
            "Target 1": round(target1, 2),
            "Target 2": round(target2, 2),
            "Reasons": ", ".join(reasons),
            "Date": str(df.index[-1].date())
        }

    except Exception:
        return None


# ================= NEWS ANALYSIS =================

POSITIVE_WORDS = [
    "profit rises", "profit jumps", "revenue rises", "growth",
    "beats estimates", "strong results", "upgrade", "bullish",
    "expansion", "new order", "order win", "dividend",
    "record profit", "market share", "positive"
]

NEGATIVE_WORDS = [
    "loss widens", "profit falls", "revenue falls", "decline",
    "misses estimates", "weak results", "downgrade", "bearish",
    "fraud", "investigation", "default", "debt concern",
    "resignation", "regulatory action", "penalty", "negative"
]


@st.cache_data(ttl=1800, show_spinner=False)
def get_stock_news(symbol):
    company = symbol.replace(".NS", "").replace(".BO", "")

    url = (
        "https://news.google.com/rss/search?q="
        + quote(company + " stock India company")
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )

    try:
        response = requests.get(
            url,
            timeout=12,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        feed = feedparser.parse(response.content)
        articles = []

        for item in feed.entries[:8]:
            title = item.get("title", "")
            link = item.get("link", "")
            published = item.get("published", "Date unavailable")

            text = title.lower()

            positive = sum(word in text for word in POSITIVE_WORDS)
            negative = sum(word in text for word in NEGATIVE_WORDS)

            articles.append({
                "Headline": title,
                "Published": published,
                "Link": link,
                "Positive": positive,
                "Negative": negative
            })

        return articles

    except Exception:
        return []


def news_impact(articles):
    if not articles:
        return "NEWS UNAVAILABLE", 0

    positive = sum(a["Positive"] for a in articles)
    negative = sum(a["Negative"] for a in articles)

    if positive > negative:
        return "POSITIVE", positive - negative

    if negative > positive:
        return "NEGATIVE", negative - positive

    return "NEUTRAL", 0


# ================= COMPANY RESULTS =================

@st.cache_data(ttl=21600, show_spinner=False)
def get_company_results(symbol):
    try:
        ticker = yf.Ticker(symbol)
        statement = ticker.quarterly_income_stmt

        if statement is None or statement.empty:
            return {
                "Revenue Growth": "Unavailable",
                "Profit Growth": "Unavailable",
                "Results Impact": "UNAVAILABLE",
                "Results Detail": "Quarterly financial data not available."
            }

        def find_row(possible_names):
            for name in possible_names:
                if name in statement.index:
                    return name
            return None

        revenue_row = find_row(["Total Revenue", "Operating Revenue"])
        profit_row = find_row(["Net Income", "Net Income Common Stockholders"])

        if revenue_row is None or profit_row is None:
            return {
                "Revenue Growth": "Unavailable",
                "Profit Growth": "Unavailable",
                "Results Impact": "UNAVAILABLE",
                "Results Detail": "Revenue or net income data not available."
            }

        revenue = statement.loc[revenue_row].dropna()
        profit = statement.loc[profit_row].dropna()

        def growth(series):
            if len(series) < 2:
                return None

            latest = float(series.iloc[0])
            previous = float(series.iloc[1])

            if previous == 0:
                return None

            return ((latest - previous) / abs(previous)) * 100

        revenue_growth = growth(revenue)
        profit_growth = growth(profit)

        if revenue_growth is None or profit_growth is None:
            impact = "LIMITED DATA"
        elif revenue_growth > 0 and profit_growth > 0:
            impact = "POSITIVE"
        elif revenue_growth < 0 and profit_growth < 0:
            impact = "NEGATIVE"
        else:
            impact = "MIXED"

        rev_text = (
            f"{revenue_growth:+.1f}% QoQ"
            if revenue_growth is not None else "Unavailable"
        )

        profit_text = (
            f"{profit_growth:+.1f}% QoQ"
            if profit_growth is not None else "Unavailable"
        )

        return {
            "Revenue Growth": rev_text,
            "Profit Growth": profit_text,
            "Results Impact": impact,
            "Results Detail": (
                "Latest reported quarter compared with previous quarter. "
                "This is not a full fundamental analysis."
            )
        }

    except Exception:
        return {
            "Revenue Growth": "Unavailable",
            "Profit Growth": "Unavailable",
            "Results Impact": "UNAVAILABLE",
            "Results Detail": "Financial data could not be retrieved."
        }


# ================= SIDEBAR =================

st.sidebar.header("Scanner Settings")

scan_limit = st.sidebar.selectbox(
    "Maximum stocks to analyse",
    [50, 100, 200],
    index=2
)

refresh = st.sidebar.button(
    "🔄 Scan Market Now",
    type="primary"
)

st.sidebar.caption("Daily candles | Swing trading | 2–20 sessions")
st.sidebar.caption("News and quarterly results are checked for shortlisted stocks.")


# ================= RUN SCANNER =================

if refresh or "scan_results" not in st.session_state:

    with st.spinner("Discovering NSE and BSE stocks..."):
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
            try:
                result = future.result()
                if result:
                    results.append(result)
            except Exception:
                pass

            progress.progress((i + 1) / total)
            status.write(f"Analysed {i + 1} of {total} stocks...")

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
        st.error("No stock data received. Please try again later.")
        st.stop()


# ================= DISPLAY RESULTS =================

if "scan_results" in st.session_state:

    result_df = st.session_state.scan_results

    st.caption("Last scan: " + st.session_state.scan_date)

    buys = result_df[result_df["Signal"] == "BUY CANDIDATE"]
    waits = result_df[result_df["Signal"] == "WAIT"]
    exits = result_df[result_df["Signal"] == "EXIT WATCH"]
    avoids = result_df[result_df["Signal"] == "AVOID"]

    a, b, c, d = st.columns(4)
    a.metric("Stocks Analysed", len(result_df))
    b.metric("Buy Candidates", len(buys))
    c.metric("Wait", len(waits))
    d.metric("Exit Watch", len(exits))

    st.divider()
    st.subheader("⭐ Top Swing Opportunities")

    if buys.empty:
        st.warning("No strong BUY candidates found. Do not force a trade.")
    else:
        for _, row in buys.head(10).iterrows():
            with st.container(border=True):
                st.markdown(f"### 🟢 {row['Stock']}")

                x1, x2, x3 = st.columns(3)
                x1.metric("Reference Price", f"₹{row['Price']:,.2f}")
                x2.metric(
                    "Entry Zone",
                    f"₹{row['Entry Low']:,.2f} – ₹{row['Entry High']:,.2f}"
                )
                x3.metric("Technical Score", f"{row['Score']}/6")

                y1, y2, y3 = st.columns(3)
                y1.metric("Stop Loss", f"₹{row['Stop Loss']:,.2f}")
                y2.metric("Target 1", f"₹{row['Target 1']:,.2f}")
                y3.metric("Target 2", f"₹{row['Target 2']:,.2f}")

                st.caption("Why shortlisted: " + row["Reasons"])
                st.caption("Data date: " + row["Date"])

    st.divider()
    st.subheader("📋 Complete Scanner Results")

    filter_signal = st.selectbox(
        "Filter stocks",
        ["ALL", "BUY CANDIDATE", "WAIT", "EXIT WATCH", "AVOID"]
    )

    display_df = result_df.copy()

    if filter_signal != "ALL":
        display_df = display_df[display_df["Signal"] == filter_signal]

    st.dataframe(
        display_df[
            [
                "Stock", "Price", "Signal", "Score", "RSI",
                "Entry Low", "Entry High", "Stop Loss",
                "Target 1", "Target 2"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download scan results",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="marketmind_scan.csv",
        mime="text/csv"
    )

    # ================= NEWS + RESULTS =================

    st.divider()
    st.subheader("📰 News & Company Results Impact")

    st.caption(
        "News and financial results are checked for the top 20 stocks "
        "ranked by technical score. This keeps scanning practical."
    )

    candidates = result_df.head(20)["Stock"].tolist()

    selected_stock = st.selectbox(
        "Select company for news and results analysis",
        candidates,
        key="news_stock"
    )

    if st.button("Analyse News & Company Results", type="primary"):

        with st.spinner("Checking latest news and quarterly results..."):

            articles = get_stock_news(selected_stock)
            news_label, news_score = news_impact(articles)
            financials = get_company_results(selected_stock)

            st.session_state["news_data"] = articles
            st.session_state["news_label"] = news_label
            st.session_state["news_score"] = news_score
            st.session_state["financial_data"] = financials
            st.session_state["news_symbol"] = selected_stock

    if st.session_state.get("news_symbol") == selected_stock:

        articles = st.session_state.get("news_data", [])
        news_label = st.session_state.get("news_label", "UNAVAILABLE")
        financials = st.session_state.get("financial_data", {})

        st.markdown(f"### {selected_stock}")

        n1, n2, n3 = st.columns(3)
        n1.metric("News Sentiment", news_label)
        n2.metric("Revenue Growth", financials.get("Revenue Growth", "Unavailable"))
        n3.metric("Profit Growth", financials.get("Profit Growth", "Unavailable"))

        st.write("**Company Results Impact:**", financials.get("Results Impact", "UNAVAILABLE"))
        st.caption(financials.get("Results Detail", ""))

        if news_label == "POSITIVE":
            st.success("News sentiment appears positive based on headline keywords.")
        elif news_label == "NEGATIVE":
            st.error("Negative keywords found in recent headlines. Review the news carefully.")
        elif news_label == "NEWS UNAVAILABLE":
            st.warning("News feed unavailable for this company.")
        else:
            st.info("News sentiment appears neutral or mixed.")

        st.markdown("**Recent headlines**")

        if articles:
            for article in articles:
                st.markdown(f"- [{article['Headline']}]({article['Link']})")
                st.caption(article["Published"])
        else:
            st.write("No recent headlines retrieved.")

        st.caption(
            "News sentiment is a simple headline-keyword estimate. "
            "It does not understand the full context of an article."
        )

    st.divider()
    st.subheader("🔍 Explain a Stock")

    explain_stock = st.selectbox(
        "Choose any scanned stock",
        result_df["Stock"].tolist(),
        key="explain_stock"
    )

    detail = result_df[result_df["Stock"] == explain_stock].iloc[0]

    st.write("**Signal:**", detail["Signal"])
    st.write("**Technical score:**", detail["Score"], "/6")
    st.write("**RSI:**", detail["RSI"])
    st.write("**Reason:**", detail["Reasons"])
    st.write("**Data date:**", detail["Date"])


# ================= DISCLAIMER =================

st.divider()

st.warning(
    "MarketMind AI is an experimental research scanner. "
    "It may not discover every NSE/BSE security. Yahoo Finance data "
    "can be delayed, incomplete or unavailable. News sentiment is "
    "keyword-based and quarterly financial data may be incomplete. "
    "Entry, stop-loss and targets are formula-based estimates, not "
    "guaranteed prices. Paper-test signals before risking real money."
)

st.caption("MarketMind AI | NSE + BSE | Swing Trading Research")
