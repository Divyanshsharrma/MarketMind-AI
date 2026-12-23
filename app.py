import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import feedparser
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============================================================
# MARKETMIND AI V3
# NSE + BSE | Swing scanner | News/results | Charts | Backtest
# ============================================================

st.set_page_config(page_title="MarketMind AI V3", page_icon="📈", layout="wide")

st.title("📈 MarketMind AI")
st.subheader("NSE + BSE | Intelligent Swing Trading Research Platform")
st.caption("Technical analysis • Liquidity • News • Quarterly results • Backtesting • Paper trading")
st.info(
    "Research prototype only. Signals and price levels are rule-based estimates, "
    "not forecasts or guaranteed returns. Verify data and prices independently."
)

MIN_PRICE = 10.0
MIN_DAILY_TRADED_VALUE = 10_000_000  # ₹1 crore
NEWS_DAYS = 30

FALLBACK_STOCKS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "ITC.NS", "LT.NS", "AXISBANK.NS", "KOTAKBANK.NS",
    "BHARTIARTL.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "NTPC.NS",
    "POWERGRID.NS", "BEL.NS", "TRENT.NS", "ADANIPORTS.NS", "BAJFINANCE.NS",
    "WIPRO.NS", "HINDALCO.NS", "ULTRACEMCO.NS", "ONGC.NS", "COALINDIA.NS",
    "JSWSTEEL.NS", "TATASTEEL.NS", "TECHM.NS", "ASIANPAINT.NS", "CIPLA.NS",
    "DRREDDY.NS", "DIVISLAB.NS", "LAURUSLABS.NS", "APOLLOHOSP.NS",
    "MAXHEALTH.NS", "INDUSINDBK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS",
    "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "DLF.NS", "GODREJPROP.NS",
    "PAYTM.NS", "JIOFIN.NS", "IRCTC.NS", "IOC.NS", "BPCL.NS", "HINDPETRO.NS",
    "GRASIM.NS", "SHREECEM.NS", "AMBUJACEM.NS", "PIDILITIND.NS", "HAVELLS.NS",
    "VOLTAS.NS", "DIXON.NS", "DMART.NS", "M&M.NS", "EICHERMOT.NS",
    "HEROMOTOCO.NS", "BAJAJ-AUTO.NS", "TVSMOTOR.NS", "ASHOKLEY.NS",
    "BHEL.NS", "HAL.NS", "BDL.NS", "MAZDOCK.NS", "RVNL.NS", "IRFC.NS",
    "RECLTD.NS", "PFC.NS", "SAIL.NS", "NMDC.NS", "VEDL.NS", "HINDZINC.NS",
    "COFORGE.NS", "PERSISTENT.NS", "MPHASIS.NS", "LTIM.NS", "HCLTECH.NS",
    "MUTHOOTFIN.NS", "CHOLAFIN.NS", "SHRIRAMFIN.NS", "AUBANK.NS",
    "BIOCON.NS", "ALKEM.NS", "TORNTPHARM.NS", "LUPIN.NS", "AUROPHARMA.NS",
    "GLENMARK.NS", "YESBANK.NS", "IDBI.NS", "RBLBANK.NS", "INDHOTEL.NS",
    "IRCON.NS", "CONCOR.NS", "GAIL.NS", "PETRONET.NS", "IGL.NS", "MGL.NS",
    "CUMMINSIND.NS", "ABB.NS", "SIEMENS.NS", "BOSCHLTD.NS"
]

ALIASES = {
    "RELIANCE": "Reliance Industries", "TCS": "Tata Consultancy Services",
    "INFY": "Infosys", "HDFCBANK": "HDFC Bank", "ICICIBANK": "ICICI Bank",
    "SBIN": "State Bank of India", "ITC": "ITC Limited", "LT": "Larsen and Toubro",
    "BHARTIARTL": "Bharti Airtel", "BAJFINANCE": "Bajaj Finance",
    "MARUTI": "Maruti Suzuki", "SUNPHARMA": "Sun Pharma", "TITAN": "Titan Company",
    "TRENT": "Trent Limited", "PAYTM": "One97 Communications Paytm",
    "JIOFIN": "Jio Financial Services", "CIPLA": "Cipla Limited",
    "WIPRO": "Wipro Limited", "HCLTECH": "HCL Technologies",
    "HINDALCO": "Hindalco Industries", "TATASTEEL": "Tata Steel",
    "ADANIPORTS": "Adani Ports", "NTPC": "NTPC Limited",
    "POWERGRID": "Power Grid Corporation", "BEL": "Bharat Electronics",
    "HAL": "Hindustan Aeronautics", "IRCTC": "IRCTC",
    "DLF": "DLF Limited", "DMART": "Avenue Supermarts DMart",
    "INDHOTEL": "Indian Hotels Company"
}

POSITIVE_WORDS = [
    "profit rises", "profit jumps", "profit surges", "revenue rises",
    "revenue jumps", "growth", "beats estimates", "strong results",
    "upgrade", "bullish", "expansion", "new order", "order win",
    "dividend", "record profit", "approval", "capacity expansion",
    "strong demand", "guidance raised", "debt reduced", "buyback"
]
NEGATIVE_WORDS = [
    "loss widens", "profit falls", "revenue falls", "decline",
    "misses estimates", "weak results", "downgrade", "bearish",
    "fraud", "investigation", "default", "debt concern",
    "regulatory action", "penalty", "sebi action", "guidance cut",
    "order cancelled", "plant shutdown", "insolvency", "bankruptcy"
]

def normalize_yf_frame(df):
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.loc[:, ~df.columns.duplicated()].copy()

@st.cache_data(ttl=3600, show_spinner=False)
def discover_stocks():
    discovered = set()
    available = False
    try:
        query = yf.EquityQuery("eq", ["region", "in"])
        for offset in range(0, 5000, 250):
            data = yf.screen(query, offset=offset, size=250,
                             sortField="ticker", sortAsc=True)
            quotes = data.get("quotes", [])
            if not quotes:
                break
            available = True
            for item in quotes:
                symbol = item.get("symbol", "")
                if symbol.endswith((".NS", ".BO")):
                    discovered.add(symbol)
            total = data.get("total", 0)
            if total and offset + len(quotes) >= total:
                break
    except Exception:
        pass
    universe = list(dict.fromkeys(FALLBACK_STOCKS + sorted(discovered)))
    return universe, len(discovered), available

def calculate_indicators(df):
    df = df.copy()
    close = df["Close"]
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()
    prev = close.shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev).abs(),
        (df["Low"] - prev).abs()
    ], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    df["AVG_VOLUME"] = df["Volume"].rolling(20).mean()
    df["HIGH20"] = df["High"].rolling(20).max().shift(1)
    df["AVG_TRADED_VALUE"] = (df["Close"] * df["Volume"]).rolling(20).mean()
    return df

@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(symbol, period="9mo"):
    try:
        raw = yf.download(symbol, period=period, interval="1d",
                          auto_adjust=True, progress=False, threads=False)
        raw = normalize_yf_frame(raw)
        needed = ["Open", "High", "Low", "Close", "Volume"]
        if raw.empty or not all(c in raw.columns for c in needed):
            return pd.DataFrame()
        raw = raw[needed].dropna(subset=["Open", "High", "Low", "Close"])
        return raw
    except Exception:
        return pd.DataFrame()

def analyse_one(symbol):
    try:
        raw = fetch_history(symbol)
        if len(raw) < 60:
            return None
        df = calculate_indicators(raw)
        last = df.iloc[-1]
        price, ema20, ema50 = map(float, [last.Close, last.EMA20, last.EMA50])
        rsi, macd, signal = map(float, [last.RSI, last.MACD, last.MACD_SIGNAL])
        atr = float(last.ATR)
        traded = float(last.AVG_TRADED_VALUE)
        avg_vol = float(last.AVG_VOLUME) if pd.notna(last.AVG_VOLUME) else np.nan
        volume = float(last.Volume)
        high20 = float(last.HIGH20) if pd.notna(last.HIGH20) else np.nan
        values = [price, ema20, ema50, rsi, macd, signal, atr, traded]
        if not all(np.isfinite(v) for v in values) or price <= 0 or atr <= 0:
            return None
        liquidity_ok = price >= MIN_PRICE and traded >= MIN_DAILY_TRADED_VALUE
        score, reasons = 0, []
        checks = [
            (price > ema20, "Price above EMA20"),
            (ema20 > ema50, "EMA20 above EMA50"),
            (macd > signal, "Positive MACD"),
            (50 <= rsi <= 68, "Healthy RSI"),
            (np.isfinite(high20) and price > high20, "20-day breakout"),
            (np.isfinite(avg_vol) and avg_vol > 0 and volume > avg_vol * 1.2,
             "Volume confirmation")
        ]
        for passed, reason in checks:
            if passed:
                score += 1
                reasons.append(reason)
        stop = price - 1.5 * atr
        risk = price - stop
        target1, target2 = price + 2*risk, price + 3*risk
        if not liquidity_ok:
            signal_name = "AVOID"
        elif score >= 5 and price > ema20 > ema50:
            signal_name = "BUY CANDIDATE"
        elif price < ema50 and macd < signal:
            signal_name = "EXIT WATCH"
        elif score >= 3:
            signal_name = "WAIT"
        else:
            signal_name = "AVOID"
        return {
            "Stock": symbol, "Price": round(price, 2), "Signal": signal_name,
            "Technical Score": score, "RSI": round(rsi, 1),
            "EMA20": round(ema20, 2), "EMA50": round(ema50, 2),
            "Avg Traded Value": round(traded, 0),
            "Liquidity": "PASS" if liquidity_ok else "FAIL",
            "Entry Low": round(price*0.995, 2),
            "Entry High": round(price*1.005, 2),
            "Stop Loss": round(stop, 2), "Target 1": round(target1, 2),
            "Target 2": round(target2, 2), "Reasons": ", ".join(reasons),
            "Date": str(df.index[-1].date())
        }
    except Exception:
        return None

def score_headline(title):
    text = title.lower()
    pos = sum(word in text for word in POSITIVE_WORDS)
    neg = sum(word in text for word in NEGATIVE_WORDS)
    return pos, neg

def recent_item(item, days=NEWS_DAYS):
    parsed = item.get("published_parsed")
    if not parsed:
        return False
    try:
        published = datetime(*parsed[:6], tzinfo=timezone.utc)
        return published >= datetime.now(timezone.utc) - timedelta(days=days)
    except Exception:
        return False

@st.cache_data(ttl=1800, show_spinner=False)
def get_stock_news(symbol):
    base = symbol.replace(".NS", "").replace(".BO", "")
    company = ALIASES.get(base, base)
    query = f'"{company}" stock India after:{(datetime.now()-timedelta(days=NEWS_DAYS)).strftime("%Y-%m-%d")}'
    url = "https://news.google.com/rss/search?q=" + quote(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        response = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        feed = feedparser.parse(response.content)
        articles = []
        for item in feed.entries:
            if not recent_item(item):
                continue
            title, link = item.get("title", ""), item.get("link", "")
            if not title or not link:
                continue
            pos, neg = score_headline(title)
            articles.append({
                "Headline": title, "Published": item.get("published", "Date unavailable"),
                "Link": link, "Positive": pos, "Negative": neg
            })
        return articles[:8]
    except Exception:
        return []

def news_impact(articles):
    if not articles:
        return "UNAVAILABLE", 0
    pos = sum(a["Positive"] for a in articles)
    neg = sum(a["Negative"] for a in articles)
    if pos > neg:
        return "POSITIVE", pos-neg
    if neg > pos:
        return "NEGATIVE", neg-pos
    return "NEUTRAL", 0

@st.cache_data(ttl=21600, show_spinner=False)
def get_company_results(symbol):
    try:
        stmt = yf.Ticker(symbol).quarterly_income_stmt
        if stmt is None or stmt.empty:
            raise ValueError("No quarterly statement")
        def row_name(options):
            return next((x for x in options if x in stmt.index), None)
        rev_name = row_name(["Total Revenue", "Operating Revenue", "Total Operating Income"])
        profit_name = row_name(["Net Income", "Net Income Common Stockholders",
                                "Net Income From Continuing Operation Net Minority Interest"])
        if rev_name is None or profit_name is None:
            raise ValueError("Missing statement rows")
        revenue, profit = stmt.loc[rev_name].dropna(), stmt.loc[profit_name].dropna()
        def growth(series, idx):
            if len(series) <= idx:
                return None
            latest, previous = float(series.iloc[0]), float(series.iloc[idx])
            if previous == 0:
                return None
            return (latest-previous)/abs(previous)*100
        rq, pq, ry, py = growth(revenue, 1), growth(profit, 1), growth(revenue, 4), growth(profit, 4)
        def fmt(x):
            return f"{x:+.1f}%" if x is not None else "Unavailable"
        if ry is not None and py is not None:
            impact = "POSITIVE" if ry > 0 and py > 0 else "NEGATIVE" if ry < 0 and py < 0 else "MIXED"
        elif rq is not None and pq is not None:
            impact = "POSITIVE" if rq > 0 and pq > 0 else "NEGATIVE" if rq < 0 and pq < 0 else "MIXED"
        else:
            impact = "LIMITED DATA"
        return {
            "Revenue QoQ": fmt(rq), "Profit QoQ": fmt(pq),
            "Revenue YoY": fmt(ry), "Profit YoY": fmt(py),
            "Results Impact": impact, "Latest Period": str(pd.to_datetime(revenue.index[0]).date()),
            "Results Detail": "YoY comparison is preferred when available; otherwise QoQ is shown."
        }
    except Exception:
        return {
            "Revenue QoQ": "Unavailable", "Profit QoQ": "Unavailable",
            "Revenue YoY": "Unavailable", "Profit YoY": "Unavailable",
            "Results Impact": "UNAVAILABLE", "Latest Period": "Unavailable",
            "Results Detail": "Quarterly data unavailable. Missing data is not a positive result."
        }

def combined_decision(row, news_label, financials):
    technical = int(row["Technical Score"])
    total = technical
    if news_label == "POSITIVE":
        total += 1
    elif news_label == "NEGATIVE":
        total -= 1
    result_label = financials.get("Results Impact", "UNAVAILABLE")
    if result_label == "POSITIVE":
        total += 1
    elif result_label == "NEGATIVE":
        total -= 1
    total = max(0, min(8, total))
    # Unknown news/results are not treated as positive. A candidate requires
    # no known negative flag, while the UI explicitly displays missing context.
    if row["Liquidity"] != "PASS":
        decision = "AVOID"
    elif row["Signal"] == "EXIT WATCH":
        decision = "EXIT WATCH"
    elif technical >= 5 and news_label != "NEGATIVE" and result_label != "NEGATIVE":
        decision = "BUY CANDIDATE"
    elif technical >= 3:
        decision = "WAIT"
    else:
        decision = "AVOID"
    return decision, total

def run_backtest(symbol, initial_capital=100000, risk_pct=1.0):
    """Simple long-only EMA/RSI/MACD daily-bar simulation, next-bar execution."""
    raw = fetch_history(symbol, "5y")
    if len(raw) < 120:
        return None, "Not enough history for a meaningful test."
    df = calculate_indicators(raw).dropna().copy()
    if len(df) < 80:
        return None, "Not enough clean indicator history."
    cash = float(initial_capital)
    qty = 0
    entry = 0.0
    stop = 0.0
    trades = []
    equity = []
    risk_fraction = risk_pct / 100.0
    for i in range(1, len(df)):
        prev, bar = df.iloc[i-1], df.iloc[i]
        # Exit checks use today's OHLC; stop is assumed hit before target if both touched.
        if qty > 0:
            exit_price, reason = None, None
            if float(bar.Low) <= stop:
                exit_price, reason = stop, "Stop"
            elif float(bar.Close) < float(bar.EMA20):
                exit_price, reason = float(bar.Close), "EMA20 exit"
            if exit_price is not None:
                cash += qty * exit_price
                pnl = (exit_price-entry)*qty
                trades.append({"Entry": entry, "Exit": exit_price, "Qty": qty,
                               "P&L": pnl, "Exit reason": reason})
                qty, entry, stop = 0, 0.0, 0.0
        # Signal from completed previous candle, entry at today's open.
        if qty == 0:
            setup = (
                float(prev.Close) > float(prev.EMA20) > float(prev.EMA50)
                and 50 <= float(prev.RSI) <= 68
                and float(prev.MACD) > float(prev.MACD_SIGNAL)
            )
            if setup:
                entry_price = float(bar.Open)
                candidate_stop = entry_price - 1.5*float(prev.ATR)
                risk_per_share = entry_price-candidate_stop
                risk_budget = cash*risk_fraction
                affordable = int(cash // entry_price) if entry_price > 0 else 0
                risk_qty = int(risk_budget/risk_per_share) if risk_per_share > 0 else 0
                buy_qty = min(affordable, risk_qty)
                if buy_qty > 0:
                    cash -= buy_qty*entry_price
                    qty, entry, stop = buy_qty, entry_price, candidate_stop
        equity.append(cash + qty*float(bar.Close))
    if qty > 0:
        last_close = float(df.iloc[-1].Close)
        cash += qty*last_close
        trades.append({"Entry": entry, "Exit": last_close, "Qty": qty,
                       "P&L": (last_close-entry)*qty, "Exit reason": "End of test"})
    final_value = cash
    curve = pd.Series(equity, index=df.index[1:1+len(equity)])
    if len(curve):
        peak = curve.cummax()
        drawdown = (curve/peak)-1
        max_dd = float(drawdown.min()*100)
    else:
        max_dd = 0.0
    trade_df = pd.DataFrame(trades)
    wins = int((trade_df["P&L"] > 0).sum()) if not trade_df.empty else 0
    count = len(trade_df)
    metrics = {
        "Initial capital": initial_capital, "Final value": final_value,
        "Return %": (final_value/initial_capital-1)*100,
        "Trades": count, "Win rate %": (wins/count*100) if count else 0,
        "Max drawdown %": max_dd, "Trade log": trade_df, "Equity curve": curve
    }
    return metrics, None

def init_paper_book():
    if "paper_cash" not in st.session_state:
        st.session_state.paper_cash = 100000.0
        st.session_state.paper_positions = {}
        st.session_state.paper_log = []

def paper_buy(symbol, price, amount):
    init_paper_book()
    amount = float(amount)
    if amount <= 0 or price <= 0:
        return False, "Enter a valid amount."
    if amount > st.session_state.paper_cash:
        return False, "Insufficient paper cash."
    qty = int(amount // price)
    if qty < 1:
        return False, "Amount is less than the price of one share."
    spent = qty*price
    positions = st.session_state.paper_positions
    old = positions.get(symbol, {"qty": 0, "cost": 0.0})
    new_qty = old["qty"]+qty
    new_cost = old["cost"]+spent
    positions[symbol] = {"qty": new_qty, "cost": new_cost}
    st.session_state.paper_cash -= spent
    st.session_state.paper_log.append({
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Action": "BUY", "Stock": symbol, "Qty": qty, "Price": price, "Value": spent
    })
    return True, f"Paper buy recorded: {qty} shares."

# Sidebar
st.sidebar.header("Scanner Settings")
scan_limit = st.sidebar.selectbox("Maximum stocks to analyse", [50, 100, 200, 300, 500], index=2)
news_limit = st.sidebar.selectbox("Stocks for news/results analysis", [10, 20, 30], index=2)
scan_button = st.sidebar.button("🔄 Scan Market Now", type="primary")
st.sidebar.caption("Daily candles • Swing-trading research • 2–20 sessions")
st.sidebar.caption("Liquidity threshold: ₹1 crore average daily traded value")
st.sidebar.caption("News window: 30 days")

if scan_button or "scan_results" not in st.session_state:
    with st.spinner("Discovering NSE/BSE symbols..."):
        universe, discovered_count, discovery_ok = discover_stocks()
    selected = universe[:scan_limit]
    progress = st.progress(0)
    status = st.empty()
    analysed = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(analyse_one, s): s for s in selected}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                item = future.result()
                if item:
                    analysed.append(item)
            except Exception:
                pass
            progress.progress(i/len(futures))
            status.caption(f"Analysed {i}/{len(futures)} symbols")
    if not analysed:
        st.error("No market data received. The data provider may be unavailable; try again later.")
        st.stop()
    df = pd.DataFrame(analysed)
    # PASS first, then higher score, then stronger liquidity.
    df["_liquid_rank"] = (df["Liquidity"] == "PASS").astype(int)
    df = df.sort_values(
        ["_liquid_rank", "Technical Score", "Avg Traded Value"],
        ascending=[False, False, False]
    ).drop(columns="_liquid_rank")
    shortlist = df[df.Liquidity == "PASS"].head(news_limit).Stock.tolist()
    news_map = {}
    if shortlist:
        st.info(f"Checking recent headlines and quarterly data for {len(shortlist)} liquid shortlisted stocks...")
        nprogress = st.progress(0)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(get_stock_news, s): s for s in shortlist}
            for i, future in enumerate(as_completed(futures), 1):
                symbol = futures[future]
                try:
                    articles = future.result()
                except Exception:
                    articles = []
                label, score = news_impact(articles)
                financials = get_company_results(symbol)
                news_map[symbol] = {
                    "News Sentiment": label, "News Score": score,
                    "Results Impact": financials["Results Impact"],
                    "Articles": articles, "Financials": financials
                }
                nprogress.progress(i/len(futures))
    df["News Sentiment"] = "NOT CHECKED"
    df["Results Impact"] = "NOT CHECKED"
    df["Combined Score"] = df["Technical Score"]
    df["Final Decision"] = df["Signal"]
    for idx, row in df.iterrows():
        symbol = row.Stock
        if symbol in news_map:
            extra = news_map[symbol]
            decision, score = combined_decision(row, extra["News Sentiment"], extra["Financials"])
            df.at[idx, "News Sentiment"] = extra["News Sentiment"]
            df.at[idx, "Results Impact"] = extra["Results Impact"]
            df.at[idx, "Combined Score"] = score
            df.at[idx, "Final Decision"] = decision
    decision_order = {"BUY CANDIDATE": 0, "WAIT": 1, "EXIT WATCH": 2, "AVOID": 3}
    df["_decision_rank"] = df["Final Decision"].map(decision_order).fillna(4)
    df = df.sort_values(
        ["_decision_rank", "Combined Score", "Technical Score", "Avg Traded Value"],
        ascending=[True, False, False, False]
    ).drop(columns="_decision_rank").reset_index(drop=True)
    st.session_state.scan_results = df
    st.session_state.news_results = news_map
    st.session_state.scan_date = datetime.now().strftime("%d %b %Y, %I:%M %p")
    st.session_state.scanned_universe = len(universe)
    st.session_state.discovered_count = discovered_count
    st.session_state.discovery_ok = discovery_ok
    st.session_state.processed_count = len(selected)

df = st.session_state.scan_results
news_map = st.session_state.get("news_results", {})
st.caption(f"Last scan: {st.session_state.scan_date} | Universe: {st.session_state.scanned_universe} | Successfully analysed: {len(df)}")
if not st.session_state.get("discovery_ok", False):
    st.warning("Yahoo symbol discovery was unavailable; curated fallback symbols were used.")

buys = df[df["Final Decision"] == "BUY CANDIDATE"]
waits = df[df["Final Decision"] == "WAIT"]
exits = df[df["Final Decision"] == "EXIT WATCH"]
avoids = df[df["Final Decision"] == "AVOID"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Stocks analysed", len(df))
m2.metric("Buy candidates", len(buys))
m3.metric("Wait", len(waits))
m4.metric("Exit watch", len(exits))

st.divider()
st.subheader("⭐ Top Swing Opportunities")
if buys.empty:
    st.warning("No strong candidates found in this scan. Do not force a trade.")
else:
    for _, row in buys.head(10).iterrows():
        with st.container(border=True):
            st.markdown(f"### 🟢 {row.Stock}")
            a, b, c = st.columns(3)
            a.metric("Reference price", f"₹{row.Price:,.2f}")
            b.metric("Entry estimate", f"₹{row['Entry Low']:,.2f} – ₹{row['Entry High']:,.2f}")
            c.metric("Combined score", f"{int(row['Combined Score'])}/8")
            x, y, z = st.columns(3)
            x.metric("Stop estimate", f"₹{row['Stop Loss']:,.2f}")
            y.metric("Target 1", f"₹{row['Target 1']:,.2f}")
            z.metric("Target 2", f"₹{row['Target 2']:,.2f}")
            st.write(f"**News:** {row['News Sentiment']} | **Results:** {row['Results Impact']}")
            st.caption("Technical reasons: " + (row.Reasons or "No qualifying conditions"))
            st.caption("These levels are estimates, not live executable orders.")

st.divider()
st.subheader("📋 Complete Scanner Results")
filter_signal = st.selectbox("Filter stocks", ["ALL", "BUY CANDIDATE", "WAIT", "EXIT WATCH", "AVOID"])
view = df if filter_signal == "ALL" else df[df["Final Decision"] == filter_signal]
show_cols = ["Stock", "Price", "Final Decision", "Technical Score", "Combined Score",
             "News Sentiment", "Results Impact", "RSI", "Liquidity", "Stop Loss", "Target 1", "Target 2"]
st.dataframe(view[show_cols], use_container_width=True, hide_index=True)
st.download_button("⬇️ Download scan CSV", df.to_csv(index=False).encode("utf-8"),
                   "marketmind_ai_v3_scan.csv", "text/csv")

st.divider()
st.subheader("🔎 Detailed Stock Intelligence")
selected_stock = st.selectbox("Choose a scanned stock", df.Stock.tolist(), key="detail_stock")
detail = df[df.Stock == selected_stock].iloc[0]
d1, d2, d3 = st.columns(3)
d1.metric("Reference price", f"₹{detail.Price:,.2f}")
d2.metric("Technical score", f"{int(detail['Technical Score'])}/6")
d3.metric("Combined score", f"{int(detail['Combined Score'])}/8")
st.write("**Decision:**", detail["Final Decision"])
st.write("**Technical reasons:**", detail.Reasons or "No qualifying conditions")
st.write("**Liquidity:**", detail.Liquidity)
st.write("**Average daily traded value:**", f"₹{detail['Avg Traded Value']:,.0f}")
chart_data = fetch_history(selected_stock)
if not chart_data.empty:
    chart_data = calculate_indicators(chart_data)
    st.markdown("#### Price and EMA chart")
    st.line_chart(chart_data[["Close", "EMA20", "EMA50"]].tail(120), use_container_width=True)
    st.markdown("#### RSI")
    st.line_chart(chart_data[["RSI"]].tail(120), use_container_width=True)
    st.markdown("#### MACD")
    st.line_chart(chart_data[["MACD", "MACD_SIGNAL"]].tail(120), use_container_width=True)
if selected_stock in news_map:
    extra = news_map[selected_stock]
    fin = extra["Financials"]
    st.markdown("#### 📰 Recent news")
    st.write("**Headline sentiment:**", extra["News Sentiment"])
    if extra["Articles"]:
        for article in extra["Articles"]:
            st.markdown(f"- [{article['Headline']}]({article['Link']})")
            st.caption(article["Published"])
    else:
        st.caption("No qualifying recent headlines retrieved.")
    st.caption("Keyword sentiment is a rough filter, not contextual AI sentiment.")
    st.markdown("#### 🏢 Quarterly results")
    r1, r2 = st.columns(2)
    r1.metric("Revenue QoQ", fin["Revenue QoQ"])
    r2.metric("Profit QoQ", fin["Profit QoQ"])
    r3, r4 = st.columns(2)
    r3.metric("Revenue YoY", fin["Revenue YoY"])
    r4.metric("Profit YoY", fin["Profit YoY"])
    st.write("**Results impact:**", fin["Results Impact"])
    st.caption("Latest reported period: " + fin["Latest Period"])
    st.caption(fin["Results Detail"])
else:
    st.info("News/results enrichment was limited to the selected shortlist; this stock was not checked.")

st.divider()
st.subheader("🧪 Historical Backtesting")
st.caption("A simplified long-only daily-bar simulation. It is not a broker-grade backtest; taxes, slippage, gaps, circuit limits and corporate actions may affect results.")
bt_symbol = st.selectbox("Stock to backtest", df.Stock.tolist(), key="bt_stock")
bt_cap = st.number_input("Starting capital (₹)", min_value=10000, max_value=10000000, value=100000, step=10000)
bt_risk = st.slider("Risk budget per trade (%)", 0.25, 2.0, 1.0, 0.25)
if st.button("Run backtest"):
    with st.spinner("Testing historical daily data..."):
        metrics, error = run_backtest(bt_symbol, int(bt_cap), float(bt_risk))
    if error:
        st.warning(error)
    else:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Final value", f"₹{metrics['Final value']:,.0f}")
        q2.metric("Total return", f"{metrics['Return %']:.2f}%")
        q3.metric("Win rate", f"{metrics['Win rate %']:.1f}%")
        q4.metric("Max drawdown", f"{metrics['Max drawdown %']:.2f}%")
        st.metric("Closed trades", metrics["Trades"])
        if not metrics["Equity curve"].empty:
            st.line_chart(metrics["Equity curve"], use_container_width=True)
        if not metrics["Trade log"].empty:
            st.dataframe(metrics["Trade log"], use_container_width=True, hide_index=True)
        else:
            st.info("No trades were triggered in this test period.")
        st.caption("Historical performance does not predict future performance.")

st.divider()
st.subheader("📝 Paper Trading Wallet")
init_paper_book()
positions = st.session_state.paper_positions
cash = st.session_state.paper_cash
paper_value = 0.0
position_rows = []
for symbol, pos in positions.items():
    live_row = df[df.Stock == symbol]
    mark = float(live_row.iloc[0].Price) if not live_row.empty else pos["cost"]/pos["qty"]
    market_value = pos["qty"]*mark
    paper_value += market_value
    position_rows.append({
        "Stock": symbol, "Quantity": pos["qty"],
        "Average cost": pos["cost"]/pos["qty"],
        "Last scanned price": mark, "Market value": market_value,
        "Unrealised P&L": market_value-pos["cost"]
    })
p1, p2, p3 = st.columns(3)
p1.metric("Paper cash", f"₹{cash:,.2f}")
p2.metric("Positions value", f"₹{paper_value:,.2f}")
p3.metric("Total paper equity", f"₹{cash+paper_value:,.2f}")
with st.form("paper_buy_form"):
    paper_symbol = st.selectbox("Stock", df.Stock.tolist(), key="paper_symbol")
    paper_amount = st.number_input("Amount to invest (₹)", min_value=100.0, value=5000.0, step=500.0)
    submit_buy = st.form_submit_button("Record paper BUY")
if submit_buy:
    live = df[df.Stock == paper_symbol].iloc[0]
    ok, message = paper_buy(paper_symbol, float(live.Price), paper_amount)
    if ok:
        st.success(message)
        st.rerun()
    else:
        st.error(message)
if position_rows:
    st.dataframe(pd.DataFrame(position_rows), use_container_width=True, hide_index=True)
else:
    st.caption("No paper positions yet.")
if st.session_state.paper_log:
    st.markdown("#### Paper trade history")
    st.dataframe(pd.DataFrame(st.session_state.paper_log), use_container_width=True, hide_index=True)
if st.button("Reset paper wallet"):
    st.session_state.paper_cash = 100000.0
    st.session_state.paper_positions = {}
    st.session_state.paper_log = []
    st.rerun()

st.divider()
st.subheader("🧠 How to interpret the scanner")
st.write(
    "- **BUY CANDIDATE:** technical conditions passed and no negative news/results flag was detected. "
    "It is not a buy instruction; unavailable news/results can still be a blind spot.\n"
    "- **WAIT:** setup is incomplete; wait for stronger confirmation.\n"
    "- **EXIT WATCH:** trend weakness is present; review an existing position against its own plan.\n"
    "- **AVOID:** liquidity or technical filters failed."
)
st.warning(
    "MarketMind AI is an experimental research tool. Yahoo Finance data may be delayed, incomplete "
    "or unavailable. News sentiment is based on headline keywords, not full-article understanding. "
    "Quarterly financial data can be missing or reported on different schedules. The backtest is "
    "simplified and excludes brokerage, taxes, slippage and several market frictions. Paper-test "
    "and independently verify every figure before considering real capital."
)
st.caption("MarketMind AI V3 | NSE + BSE | Swing Trading Research")
