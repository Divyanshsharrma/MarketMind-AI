
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import feedparser
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor, as_completed

# =====================================================
# MARKETMIND AI V2
# NSE + BSE | Swing Trading | News + Results Intelligence
# =====================================================

st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📈",
    layout="wide"
)

st.title("📈 MarketMind AI")
st.subheader("NSE + BSE | Intelligent Swing Trading Scanner")
st.caption(
    "Technical Analysis • Liquidity • News Impact • "
    "Quarterly Results • Risk Management"
)

st.info(
    "Research prototype. Signals are estimates based on available "
    "market data and rules. They are not guaranteed predictions."
)

# =====================================================
# CONFIGURATION
# =====================================================

MIN_PRICE = 10
MIN_DAILY_TRADED_VALUE = 1_00_00_000  # ₹1 crore
NEWS_DAYS = 30
NEWS_CHECK_LIMIT = 30

FALLBACK_STOCKS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "SBIN.NS", "ITC.NS", "LT.NS",
    "AXISBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS",
    "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "NTPC.NS",
    "POWERGRID.NS", "BEL.NS", "TRENT.NS", "ADANIPORTS.NS",
    "BAJFINANCE.NS", "WIPRO.NS", "HINDALCO.NS",
    "ULTRACEMCO.NS", "ONGC.NS", "COALINDIA.NS",
    "JSWSTEEL.NS", "TATASTEEL.NS", "TECHM.NS",
    "ASIANPAINT.NS", "CIPLA.NS", "DRREDDY.NS",
    "DIVISLAB.NS", "LAURUSLABS.NS", "APOLLOHOSP.NS",
    "MAXHEALTH.NS", "INDUSINDBK.NS", "FEDERALBNK.NS",
    "IDFCFIRSTB.NS", "PNB.NS", "BANKBARODA.NS",
    "CANBK.NS", "DLF.NS", "GODREJPROP.NS",
    "OBEROIRLTY.NS", "PAYTM.NS", "JIOFIN.NS",
    "IRCTC.NS", "IOC.NS", "BPCL.NS", "HINDPETRO.NS",
    "GRASIM.NS", "SHREECEM.NS", "AMBUJACEM.NS",
    "ACC.NS", "PIDILITIND.NS", "HAVELLS.NS",
    "VOLTAS.NS", "DIXON.NS", "DMART.NS", "NYKAA.NS",
    "M&M.NS", "EICHERMOT.NS", "HEROMOTOCO.NS",
    "BAJAJ-AUTO.NS", "TVSMOTOR.NS", "ASHOKLEY.NS",
    "BHEL.NS", "HAL.NS", "BDL.NS", "MAZDOCK.NS",
    "RVNL.NS", "IRFC.NS", "RECLTD.NS", "PFC.NS",
    "SAIL.NS", "NMDC.NS", "VEDL.NS", "HINDZINC.NS",
    "COFORGE.NS", "PERSISTENT.NS", "MPHASIS.NS",
    "LTIM.NS", "HCLTECH.NS", "MUTHOOTFIN.NS",
    "CHOLAFIN.NS", "SHRIRAMFIN.NS", "AUBANK.NS",
    "BIOCON.NS", "ALKEM.NS", "TORNTPHARM.NS",
    "LUPIN.NS", "AUROPHARMA.NS", "GLENMARK.NS",
    "YESBANK.NS", "IDBI.NS", "RBLBANK.NS",
    "INDHOTEL.NS", "IRCON.NS", "CONCOR.NS",
    "GAIL.NS", "PETRONET.NS", "IGL.NS", "MGL.NS",
    "CUMMINSIND.NS", "ABB.NS", "SIEMENS.NS",
    "BOSCHLTD.NS"
]

# Company aliases improve news relevance for common companies.
COMPANY_ALIASES = {
    "RELIANCE": "Reliance Industries",
    "TCS": "Tata Consultancy Services",
    "INFY": "Infosys",
    "HDFCBANK": "HDFC Bank",
    "ICICIBANK": "ICICI Bank",
    "SBIN": "State Bank of India",
    "ITC": "ITC Limited",
    "BHARTIARTL": "Bharti Airtel",
    "BAJFINANCE": "Bajaj Finance",
    "TATAMOTORS": "Tata Motors",
    "MARUTI": "Maruti Suzuki",
    "SUNPHARMA": "Sun Pharma",
    "LT": "Larsen and Toubro",
    "TITAN": "Titan Company",
    "TRENT": "Trent Limited",
    "ZOMATO": "Eternal Limited Zomato",
    "PAYTM": "One97 Communications Paytm",
    "JIOFIN": "Jio Financial Services",
    "CIPLA": "Cipla Limited",
    "WIPRO": "Wipro Limited",
    "HCLTECH": "HCL Technologies",
    "HINDALCO": "Hindalco Industries",
    "TATASTEEL": "Tata Steel",
    "ADANIPORTS": "Adani Ports",
    "NTPC": "NTPC Limited",
    "POWERGRID": "Power Grid Corporation",
    "BEL": "Bharat Electronics",
    "HAL": "Hindustan Aeronautics",
    "IRCTC": "IRCTC",
    "DLF": "DLF Limited",
    "DMART": "Avenue Supermarts DMart",
    "INDHOTEL": "Indian Hotels Company"
}

POSITIVE_WORDS = [
    "profit rises", "profit jumps", "profit surges",
    "revenue rises", "revenue jumps", "growth",
    "beats estimates", "strong results", "upgrade",
    "bullish", "expansion", "new order", "order win",
    "dividend", "record profit", "market share gains",
    "approval", "capacity expansion", "strong demand",
    "guidance raised", "debt reduced", "buyback"
]

NEGATIVE_WORDS = [
    "loss widens", "profit falls", "revenue falls",
    "decline", "misses estimates", "weak results",
    "downgrade", "bearish", "fraud", "investigation",
    "default", "debt concern", "resignation",
    "regulatory action", "penalty", "sebi action",
    "guidance cut", "order cancelled", "plant shutdown",
    "insolvency", "bankruptcy", "accounting irregularities"
]

# =====================================================
# STOCK DISCOVERY
# =====================================================

@st.cache_data(ttl=3600, show_spinner=False)
def discover_stocks():
    discovered = set()
    yahoo_available = False

    try:
        query = yf.EquityQuery("eq", ["region", "in"])

        for offset in range(0, 5000, 250):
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

            yahoo_available = True

            for item in quotes:
                symbol = item.get("symbol", "")

                if symbol.endswith(".NS") or symbol.endswith(".BO"):
                    discovered.add(symbol)

            total = data.get("total", 0)

            if total and offset + len(quotes) >= total:
                break

    except Exception:
        pass

    # Put known liquid stocks first, then add discovered symbols.
    universe = list(dict.fromkeys(
        FALLBACK_STOCKS + sorted(discovered)
    ))

    return universe, len(discovered), yahoo_available


# =====================================================
# TECHNICAL INDICATORS
# =====================================================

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
        alpha=1 / 14, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14, min_periods=14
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

    prev_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()
    df["AVG_VOLUME"] = df["Volume"].rolling(20).mean()
    df["HIGH20"] = df["High"].rolling(20).max().shift(1)

    df["AVG_TRADED_VALUE"] = (
        df["Close"] * df["Volume"]
    ).rolling(20).mean()

    return df


# =====================================================
# ANALYSE ONE STOCK
# =====================================================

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

        if not all(col in df.columns for col in required):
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
        volume = float(last["Volume"])
        avg_volume = float(last["AVG_VOLUME"])
        traded_value = float(last["AVG_TRADED_VALUE"])
        high20 = float(last["HIGH20"])

        values = [
            price, ema20, ema50, rsi,
            macd, macd_signal, atr, traded_value
        ]

        if not all(np.isfinite(x) for x in values):
            return None

        if price <= 0 or atr <= 0:
            return None

        # Liquidity and price filters.
        liquidity_ok = (
            price >= MIN_PRICE
            and traded_value >= MIN_DAILY_TRADED_VALUE
        )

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

        if price > high20:
            score += 1
            reasons.append("20-day breakout")

        if np.isfinite(avg_volume) and avg_volume > 0:
            if volume > avg_volume * 1.2:
                score += 1
                reasons.append("Volume confirmation")

        # Illustrative ATR-based risk estimates.
        stop = price - (1.5 * atr)
        risk = price - stop
        target1 = price + (2 * risk)
        target2 = price + (3 * risk)

        if not liquidity_ok:
            signal = "AVOID - LOW LIQUIDITY"
        elif score >= 5 and price > ema20 > ema50:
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
            "Technical Score": score,
            "RSI": round(rsi, 1),
            "EMA20": round(ema20, 2),
            "EMA50": round(ema50, 2),
            "Avg Traded Value": round(traded_value, 0),
            "Liquidity": "PASS" if liquidity_ok else "FAIL",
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


# =====================================================
# NEWS ANALYSIS
# =====================================================

def score_headline(title):
    text = title.lower()

    positive = sum(
        1 for word in POSITIVE_WORDS if word in text
    )

    negative = sum(
        1 for word in NEGATIVE_WORDS if word in text
    )

    return positive, negative


def is_recent(item, days=NEWS_DAYS):
    published = item.get("published_parsed")

    if not published:
        return False

    try:
        published_date = datetime(
            *published[:6], tzinfo=timezone.utc
        )

        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        return published_date >= cutoff

    except Exception:
        return False


@st.cache_data(ttl=1800, show_spinner=False)
def get_stock_news(symbol):
    base = symbol.replace(".NS", "").replace(".BO", "")
    company = COMPANY_ALIASES.get(base, base)

    query = (
        f'"{company}" stock India '
        f'after:{(datetime.now() - timedelta(days=NEWS_DAYS)).strftime("%Y-%m-%d")}'
    )

    url = (
        "https://news.google.com/rss/search?q="
        + quote(query)
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )

    try:
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        response.raise_for_status()

        feed = feedparser.parse(response.content)
        articles = []

        for item in feed.entries:
            if not is_recent(item):
                continue

            title = item.get("title", "")
            link = item.get("link", "")

            if not title or not link:
                continue

            positive, negative = score_headline(title)

            articles.append({
                "Headline": title,
                "Published": item.get("published", "Date unavailable"),
                "Link": link,
                "Positive": positive,
                "Negative": negative
            })

        # Newest first; retain at most 8.
        articles = articles[:8]

        return articles

    except Exception:
        return []


def news_impact(articles):
    if not articles:
        return "UNAVAILABLE", 0

    positive = sum(a["Positive"] for a in articles)
    negative = sum(a["Negative"] for a in articles)

    if positive > negative:
        return "POSITIVE", positive - negative

    if negative > positive:
        return "NEGATIVE", negative - positive

    return "NEUTRAL", 0


# =====================================================
# QUARTERLY COMPANY RESULTS
# =====================================================

@st.cache_data(ttl=21600, show_spinner=False)
def get_company_results(symbol):
    try:
        ticker = yf.Ticker(symbol)
        statement = ticker.quarterly_income_stmt

        if statement is None or statement.empty:
            raise ValueError("No quarterly statement")

        def find_row(names):
            for name in names:
                if name in statement.index:
                    return name
            return None

        revenue_row = find_row([
            "Total Revenue",
            "Operating Revenue",
            "Total Operating Income"
        ])

        profit_row = find_row([
            "Net Income",
            "Net Income Common Stockholders",
            "Net Income From Continuing Operation Net Minority Interest"
        ])

        if revenue_row is None or profit_row is None:
            raise ValueError("Required financial rows missing")

        revenue = statement.loc[revenue_row].dropna()
        profit = statement.loc[profit_row].dropna()

        def calculate_growth(series, comparison_index):
            if len(series) <= comparison_index:
                return None

            latest = float(series.iloc[0])
            previous = float(series.iloc[comparison_index])

            if previous == 0:
                return None

            return (
                (latest - previous) / abs(previous)
            ) * 100

        # Latest quarter vs previous quarter.
        revenue_qoq = calculate_growth(revenue, 1)
        profit_qoq = calculate_growth(profit, 1)

        # Latest quarter vs same quarter last year.
        revenue_yoy = calculate_growth(revenue, 4)
        profit_yoy = calculate_growth(profit, 4)

        def fmt(value):
            return (
                f"{value:+.1f}%"
                if value is not None else "Unavailable"
            )

        if revenue_yoy is not None and profit_yoy is not None:
            if revenue_yoy > 0 and profit_yoy > 0:
                impact = "POSITIVE"
            elif revenue_yoy < 0 and profit_yoy < 0:
                impact = "NEGATIVE"
            else:
                impact = "MIXED"
        elif revenue_qoq is not None and profit_qoq is not None:
            if revenue_qoq > 0 and profit_qoq > 0:
                impact = "POSITIVE"
            elif revenue_qoq < 0 and profit_qoq < 0:
                impact = "NEGATIVE"
            else:
                impact = "MIXED"
        else:
            impact = "LIMITED DATA"

        latest_period = str(
            pd.to_datetime(revenue.index[0]).date()
        )

        return {
            "Revenue QoQ": fmt(revenue_qoq),
            "Profit QoQ": fmt(profit_qoq),
            "Revenue YoY": fmt(revenue_yoy),
            "Profit YoY": fmt(profit_yoy),
            "Results Impact": impact,
            "Latest Period": latest_period,
            "Results Detail": (
                "Growth is calculated from reported quarterly income "
                "statement figures. YoY is preferred when available."
            )
        }

    except Exception:
        return {
            "Revenue QoQ": "Unavailable",
            "Profit QoQ": "Unavailable",
            "Revenue YoY": "Unavailable",
            "Profit YoY": "Unavailable",
            "Results Impact": "UNAVAILABLE",
            "Latest Period": "Unavailable",
            "Results Detail": (
                "Quarterly financial data could not be retrieved. "
                "Do not interpret missing data as good results."
            )
        }


# =====================================================
# COMBINED DECISION ENGINE
# =====================================================

def combined_decision(row, news_label, financials):
    technical = int(row["Technical Score"])
    liquidity = row["Liquidity"]
    results = financials.get("Results Impact", "UNAVAILABLE")

    # Technical score contributes up to 6.
    # News and results add context, not certainty.
    total = technical

    if news_label == "POSITIVE":
        total += 1
    elif news_label == "NEGATIVE":
        total -= 1

    if results == "POSITIVE":
        total += 1
    elif results == "NEGATIVE":
        total -= 1

    total = max(0, min(8, total))

    if liquidity != "PASS":
        decision = "AVOID"
    elif technical >= 5 and news_label != "NEGATIVE" and results != "NEGATIVE":
        decision = "BUY CANDIDATE"
    elif row["Signal"] == "EXIT WATCH":
        decision = "EXIT WATCH"
    elif technical >= 3:
        decision = "WAIT"
    else:
        decision = "AVOID"

    return decision, total


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.header("Scanner Settings")

scan_limit = st.sidebar.selectbox(
    "Maximum stocks to analyse",
    [50, 100, 200, 300, 500],
    index=2
)

news_limit = st.sidebar.selectbox(
    "Stocks for automatic news/results analysis",
    [10, 20, 30],
    index=2
)

refresh = st.sidebar.button(
    "🔄 Scan Market Now",
    type="primary"
)

st.sidebar.caption("Daily candles | Swing trading | 2–20 sessions")
st.sidebar.caption("Liquidity filter: ₹1 crore average daily traded value")
st.sidebar.caption("News window: latest 30 days")


# =====================================================
# RUN SCANNER
# =====================================================

if refresh or "scan_results" not in st.session_state:

    with st.spinner("Discovering NSE and BSE stocks..."):
        universe, discovered_count, yahoo_available = discover_stocks()

    st.write(f"Discovered symbols: **{len(universe)}**")

    if not yahoo_available:
        st.warning(
            "Yahoo discovery was unavailable. The scanner is using "
            "its curated fallback universe plus any available symbols."
        )

    selected = universe[:scan_limit]

    progress = st.progress(0)
    status = st.empty()
    results = []

    with ThreadPoolExecutor(max_workers=5) as executor:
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

            status.write(
                f"Processed {i + 1} of {total} stocks..."
            )

    if not results:
        st.error(
            "No stock data received. The data provider may be "
            "temporarily unavailable. Please try again later."
        )
        st.stop()

    result_df = pd.DataFrame(results)

    # Rank liquid stocks first, then technical score.
    result_df = result_df.sort_values(
        ["Liquidity", "Technical Score", "RSI"],
        ascending=[True, False, True]
    )

    # Automatic news/results analysis for top technically ranked,
    # liquid stocks only. This avoids excessive requests.
    st.info(
        f"Checking recent news and quarterly results for up to "
        f"{news_limit} shortlisted stocks..."
    )

    shortlist = result_df[
        result_df["Liquidity"] == "PASS"
    ].head(news_limit)["Stock"].tolist()

    news_results = {}

    news_progress = st.progress(0)

    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = {
            executor.submit(get_stock_news, symbol): symbol
            for symbol in shortlist
        }

        total_news = len(jobs)

        for i, future in enumerate(as_completed(jobs)):
            symbol = jobs[future]

            try:
                articles = future.result()
            except Exception:
                articles = []

            label, score = news_impact(articles)
            financials = get_company_results(symbol)

            news_results[symbol] = {
                "News Sentiment": label,
                "News Score": score,
                "Results Impact": financials["Results Impact"],
                "Revenue YoY": financials["Revenue YoY"],
                "Profit YoY": financials["Profit YoY"],
                "Articles": articles,
                "Financials": financials
            }

            news_progress.progress((i + 1) / total_news)

    # Attach enrichment to scanner results.
    result_df["News Sentiment"] = "NOT CHECKED"
    result_df["Results Impact"] = "NOT CHECKED"
    result_df["Combined Score"] = result_df["Technical Score"]
    result_df["Final Decision"] = result_df["Signal"]

    for index, row in result_df.iterrows():
        symbol = row["Stock"]

        if symbol in news_results:
            extra = news_results[symbol]

            decision, combined_score = combined_decision(
                row,
                extra["News Sentiment"],
                extra["Financials"]
            )

            result_df.at[index, "News Sentiment"] = extra["News Sentiment"]
            result_df.at[index, "Results Impact"] = extra["Results Impact"]
            result_df.at[index, "Combined Score"] = combined_score
            result_df.at[index, "Final Decision"] = decision

    result_df = result_df.sort_values(
        ["Final Decision", "Combined Score", "Technical Score"],
        ascending=[True, False, False]
    )

    st.session_state.scan_results = result_df
    st.session_state.news_results = news_results
    st.session_state.scan_date = datetime.now().strftime(
        "%d %b %Y, %I:%M %p"
    )
    st.session_state.scanned_universe = len(universe)
    st.session_state.processed_count = len(selected)


# =====================================================
# DISPLAY RESULTS
# =====================================================

if "scan_results" in st.session_state:

    result_df = st.session_state.scan_results
    news_results = st.session_state.get("news_results", {})

    st.caption("Last scan: " + st.session_state.scan_date)

    st.caption(
        f"Universe: {st.session_state.scanned_universe} symbols | "
        f"Queued: {st.session_state.processed_count} | "
        f"Successfully analysed: {len(result_df)}"
    )

    buys = result_df[result_df["Final Decision"] == "BUY CANDIDATE"]
    waits = result_df[result_df["Final Decision"] == "WAIT"]
    exits = result_df[result_df["Final Decision"] == "EXIT WATCH"]
    avoids = result_df[
        result_df["Final Decision"].astype(str).str.startswith("AVOID")
    ]

    a, b, c, d = st.columns(4)

    a.metric("Stocks Analysed", len(result_df))
    b.metric("Buy Candidates", len(buys))
    c.metric("Wait", len(waits))
    d.metric("Exit Watch", len(exits))

    st.divider()

    # -------------------------------------------------
    # TOP OPPORTUNITIES
    # -------------------------------------------------

    st.subheader("⭐ Top Swing Opportunities")

    if buys.empty:
        st.warning(
            "No strong BUY candidates found. Do not force a trade. "
            "Wait for better setups."
        )

    else:
        for _, row in buys.head(10).iterrows():

            with st.container(border=True):

                st.markdown(f"### 🟢 {row['Stock']}")

                x1, x2, x3 = st.columns(3)

                x1.metric(
                    "Reference Price",
                    f"₹{row['Price']:,.2f}"
                )

                x2.metric(
                    "Entry Zone",
                    f"₹{row['Entry Low']:,.2f} – "
                    f"₹{row['Entry High']:,.2f}"
                )

                x3.metric(
                    "Combined Score",
                    f"{row['Combined Score']}/8"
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

                st.write(
                    f"**News:** {row['News Sentiment']} | "
                    f"**Results:** {row['Results Impact']}"
                )

                st.caption("Technical reasons: " + row["Reasons"])
                st.caption("Data date: " + row["Date"])

    # -------------------------------------------------
    # COMPLETE SCANNER TABLE
    # -------------------------------------------------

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
        if filter_signal == "AVOID":
            display_df = display_df[
                display_df["Final Decision"].astype(str).str.startswith("AVOID")
            ]
        else:
            display_df = display_df[
                display_df["Final Decision"] == filter_signal
            ]

    columns = [
        "Stock", "Price", "Final Decision",
        "Technical Score", "Combined Score",
        "News Sentiment", "Results Impact",
        "RSI", "Liquidity", "Stop Loss",
        "Target 1", "Target 2"
    ]

    st.dataframe(
        display_df[columns],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download complete scan",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="marketmind_ai_scan.csv",
        mime="text/csv"
    )

    # -------------------------------------------------
    # INDIVIDUAL STOCK INTELLIGENCE
    # -------------------------------------------------

    st.divider()
    st.subheader("🔍 Detailed Stock Intelligence")

    selected_stock = st.selectbox(
        "Choose a scanned stock",
        result_df["Stock"].tolist(),
        key="detail_stock"
    )

    detail = result_df[
        result_df["Stock"] == selected_stock
    ].iloc[0]

    st.markdown(f"### {selected_stock}")

    p1, p2, p3 = st.columns(3)

    p1.metric("Current Reference Price", f"₹{detail['Price']:,.2f}")
    p2.metric("Technical Score", f"{detail['Technical Score']}/6")
    p3.metric("Combined Score", f"{detail['Combined Score']}/8")

    st.write("**Final Decision:**", detail["Final Decision"])
    st.write("**Technical Reasons:**", detail["Reasons"])
    st.write("**Liquidity:**", detail["Liquidity"])
    st.write("**Average Daily Traded Value:**",
             f"₹{detail['Avg Traded Value']:,.0f}")

    if selected_stock in news_results:

        extra = news_results[selected_stock]
        financials = extra["Financials"]

        st.divider()
        st.markdown("### 📰 News Impact")

        st.write("**News sentiment:**", extra["News Sentiment"])

        if extra["News Sentiment"] == "POSITIVE":
            st.success("Positive headline keywords detected.")
        elif extra["News Sentiment"] == "NEGATIVE":
            st.error("Negative headline keywords detected. Review the stories.")
        elif extra["News Sentiment"] == "UNAVAILABLE":
            st.warning("No usable recent news was retrieved.")
        else:
            st.info("No clear positive or negative headline signal.")

        if extra["Articles"]:
            for article in extra["Articles"]:
                st.markdown(
                    f"- [{article['Headline']}]({article['Link']})"
                )
                st.caption(article["Published"])
        else:
            st.write("No qualifying recent headlines found.")

        st.caption(
            "Headline sentiment is a simple keyword estimate. "
            "It does not understand the full context of each article."
        )

        st.divider()
        st.markdown("### 🏢 Quarterly Company Results")

        f1, f2 = st.columns(2)

        f1.metric("Revenue Growth QoQ", financials["Revenue QoQ"])
        f2.metric("Profit Growth QoQ", financials["Profit QoQ"])

        f3, f4 = st.columns(2)

        f3.metric("Revenue Growth YoY", financials["Revenue YoY"])
        f4.metric("Profit Growth YoY", financials["Profit YoY"])

        st.write("**Results impact:**", financials["Results Impact"])
        st.caption("Latest financial period: " + financials["Latest Period"])
        st.caption(financials["Results Detail"])

    else:
        st.info(
            "Automatic news and results analysis was limited to the "
            "shortlisted stocks. This stock was not in that shortlist."
        )

    # -------------------------------------------------
    # SIMPLE DECISION EXPLANATION
    # -------------------------------------------------

    st.divider()
    st.subheader("🧠 What does this mean?")

    if detail["Final Decision"] == "BUY CANDIDATE":
        st.success(
            "This stock passed the current technical and available "
            "context filters. It is a research candidate, not an instruction "
            "to buy immediately. Check live price, market conditions and risk."
        )

    elif detail["Final Decision"] == "EXIT WATCH":
        st.warning(
            "Weakness is visible in the technical trend. Review any existing "
            "position and your predefined exit plan."
        )

    elif str(detail["Final Decision"]).startswith("AVOID"):
        st.error(
            "This stock failed one or more filters. Avoid treating it as "
            "a current swing opportunity."
        )

    else:
        st.info(
            "The setup is not strong enough yet. Wait for clearer confirmation."
        )

    st.caption(
        "Entry zone, stop-loss and targets are formula-based estimates "
        "using recent volatility. They are not guaranteed prices."
    )


# =====================================================
# DISCLAIMER
# =====================================================

st.divider()

st.warning(
    "MarketMind AI is an experimental research scanner. It cannot "
    "guarantee discovery of every NSE/BSE security. Yahoo Finance data "
    "may be delayed, incomplete or unavailable. News sentiment is "
    "headline-keyword based, not full article understanding. Quarterly "
    "financial data may be missing or reported on different schedules. "
    "The scanner does not account for every corporate action, circuit "
    "limit, event risk or market condition. Paper-test before risking "
    "real money."
)

st.caption(
    "MarketMind AI V2 | NSE + BSE | Swing Trading Research"
)
