
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import time

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="MarketMind AI Scanner",
    page_icon="📈",
    layout="wide"
)

st.title("📈 MarketMind AI")
st.subheader("NSE + BSE | Swing Trading Intelligence")
st.caption(
    "200+ stock universe • Technical scoring • "
    "Liquidity checks • Risk management"
)

st.info(
    "Research prototype only. Signals are rule-based "
    "candidates, not guaranteed profitable recommendations."
)

# =====================================================
# STOCK UNIVERSE
# =====================================================

# Curated NSE symbol list used as a fallback.
# Yahoo Finance discovery may add further NSE/BSE symbols.

FALLBACK_STOCKS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "SBIN.NS", "ITC.NS", "LT.NS",
    "AXISBANK.NS", "KOTAKBANK.NS", "BHARTIARTL.NS",
    "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS", "NTPC.NS",
    "POWERGRID.NS", "BEL.NS", "TRENT.NS", "ADANIPORTS.NS",
    "BAJFINANCE.NS", "WIPRO.NS", "HINDALCO.NS",
    "ULTRACEMCO.NS", "ONGC.NS", "COALINDIA.NS",
    "JSWSTEEL.NS", "TATASTEEL.NS", "TECHM.NS",
    "ASIANPAINT.NS", "HCLTECH.NS", "DRREDDY.NS",
    "CIPLA.NS", "EICHERMOT.NS", "GRASIM.NS",
    "HINDUNILVR.NS", "INDUSINDBK.NS", "DIVISLAB.NS",
    "APOLLOHOSP.NS", "BAJAJFINSV.NS", "BPCL.NS",
    "BRITANNIA.NS", "HEROMOTOCO.NS", "TATACONSUM.NS",
    "TATAPOWER.NS", "PIDILITIND.NS", "DABUR.NS",
    "GAIL.NS", "IOC.NS", "JINDALSTEL.NS",
    "VEDL.NS", "DLF.NS", "GODREJCP.NS",
    "HAVELLS.NS", "SIEMENS.NS", "ABB.NS",
    "BOSCHLTD.NS", "AMBUJACEM.NS", "SHREECEM.NS",
    "INDIGO.NS", "ZOMATO.NS", "ETERNAL.NS",
    "PAYTM.NS", "POLICYBZR.NS", "NYKAA.NS",
    "DMART.NS", "NAUKRI.NS", "IRCTC.NS",
    "IRFC.NS", "RVNL.NS", "HAL.NS",
    "BHEL.NS", "HUDCO.NS", "PFC.NS",
    "RECLTD.NS", "NHPC.NS", "SJVN.NS",
    "CANBK.NS", "BANKBARODA.NS", "PNB.NS",
    "UNIONBANK.NS", "IDFCFIRSTB.NS", "FEDERALBNK.NS",
    "BANDHANBNK.NS", "AUBANK.NS", "YESBANK.NS",
    "RBLBANK.NS", "IDBI.NS", "INDIANB.NS",
    "MUTHOOTFIN.NS", "CHOLAFIN.NS", "SHRIRAMFIN.NS",
    "MANAPPURAM.NS", "LICHSGFIN.NS", "ABCAPITAL.NS",
    "SBILIFE.NS", "HDFCLIFE.NS", "ICICIPRULI.NS",
    "ICICIGI.NS", "MAXHEALTH.NS", "FORTIS.NS",
    "LUPIN.NS", "AUROPHARMA.NS", "BIOCON.NS",
    "ALKEM.NS", "TORNTPHARM.NS", "ZYDUSLIFE.NS",
    "GLENMARK.NS", "LAURUSLABS.NS", "PERSISTENT.NS",
    "COFORGE.NS", "MPHASIS.NS", "LTIM.NS",
    "OFSS.NS", "KPITTECH.NS", "TATAELXSI.NS",
    "CYIENT.NS", "HAPPSTMNDS.NS", "BSOFT.NS",
    "SONACOMS.NS", "MOTHERSON.NS", "ASHOKLEY.NS",
    "TVSMOTOR.NS", "BAJAJ-AUTO.NS", "MRF.NS",
    "APOLLOTYRE.NS", "BALKRISIND.NS", "EXIDEIND.NS",
    "ARE&M.NS", "UNOMINDA.NS", "ESCORTS.NS",
    "CONCOR.NS", "DELHIVERY.NS", "BLUEDART.NS",
    "ADANIENT.NS", "ADANIGREEN.NS", "ADANIPOWER.NS",
    "ADANITOTAL.NS", "AMARAJABAT.NS", "CUMMINSIND.NS",
    "THERMAX.NS", "VOLTAS.NS", "BLUESTARCO.NS",
    "CROMPTON.NS", "POLYCAB.NS", "KEI.NS",
    "DIXON.NS", "KAYNES.NS", "KFINTECH.NS",
    "CDSL.NS", "BSE.NS", "MCX.NS",
    "ANGELONE.NS", "IIFL.NS", "MOTILALOFS.NS",
    "CAMS.NS", "JIOFIN.NS", "PAYTM.NS",
    "LODHA.NS", "OBEROIRLTY.NS", "GODREJPROP.NS",
    "PRESTIGE.NS", "PHOENIXLTD.NS", "BRIGADE.NS",
    "SUPREMEIND.NS", "ASTRAL.NS", "KANSAINER.NS",
    "BERGEPAINT.NS", "INDIGOPNTS.NS", "PAGEIND.NS",
    "VBL.NS", "UNITDSPR.NS", "COLPAL.NS",
    "MARICO.NS", "JUBLFOOD.NS", "DEVYANI.NS",
    "BIKAJI.NS", "PATANJALI.NS", "EMAMILTD.NS",
    "RADICO.NS", "UBL.NS", "TATACHEM.NS",
    "DEEPAKNTR.NS", "SRF.NS", "PIIND.NS",
    "UPL.NS", "COROMANDEL.NS", "CHAMBLFERT.NS",
    "AARTIIND.NS", "ATUL.NS", "NAVINFLUOR.NS",
    "FLUOROCHEM.NS", "GUJGASLTD.NS", "IGL.NS",
    "MGL.NS", "PETRONET.NS", "OIL.NS",
    "NMDC.NS", "SAIL.NS", "NATIONALUM.NS",
    "HINDZINC.NS", "APLAPOLLO.NS", "RATNAMANI.NS",
    "JSL.NS", "JINDALSAW.NS", "WELCORP.NS",
    "RITES.NS", "NBCC.NS", "NCC.NS",
    "KNRCON.NS", "IRB.NS", "ASHOKA.NS",
    "GMRAIRPORT.NS", "GMRP&UI.NS", "MAZDOCK.NS",
    "COCHINSHIP.NS", "GRSE.NS", "BDL.NS",
    "BEML.NS", "DATAPATTNS.NS", "ASTRAMICRO.NS",
    "ZEEL.NS", "SUNTV.NS", "PVRINOX.NS",
    "NETWORK18.NS", "INOXWIND.NS", "SUZLON.NS",
    "IREDA.NS", "KPI.NS", "CESC.NS",
    "TORNTPOWER.NS", "JSWENERGY.NS", "TATACOMM.NS",
    "INDUSTOWER.NS", "RAILTEL.NS", "HFCL.NS",
    "ROUTE.NS", "TANLA.NS", "INTELLECT.NS"
]

# =====================================================
# STOCK DISCOVERY
# =====================================================

@st.cache_data(ttl=1800, show_spinner=False)
def discover_stocks():

    symbols = set(FALLBACK_STOCKS)
    discovery_error = None

    try:
        query = yf.EquityQuery(
            "eq", ["region", "in"]
        )

        for offset in range(0, 5000, 250):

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

                if symbol.endswith((".NS", ".BO")):
                    symbols.add(symbol)

            total = result.get("total", 0)

            if total and offset + len(quotes) >= total:
                break

            if len(quotes) < 250:
                break

    except Exception as e:
        discovery_error = str(e)

    return sorted(symbols), discovery_error


# =====================================================
# INDICATORS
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
        alpha=1 / 14,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14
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

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()

    df["AVG_VOLUME"] = df["Volume"].rolling(20).mean()

    df["AVG_VALUE"] = (
        df["Close"] * df["Volume"]
    ).rolling(20).mean()

    df["HIGH20"] = (
        df["High"].rolling(20).max().shift(1)
    )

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
            threads=False,
            timeout=15
        )

        if df.empty or len(df) < 60:
            return None, "Insufficient price history"

        if isinstance(df.columns, pd.MultiIndex):

            # Handle yfinance MultiIndex columns
            if symbol in df.columns.get_level_values(-1):
                df = df.xs(
                    symbol,
                    axis=1,
                    level=-1
                )

            else:
                df.columns = df.columns.get_level_values(0)

        needed = [
            "Open", "High", "Low", "Close", "Volume"
        ]

        if not all(col in df.columns for col in needed):
            return None, "Missing OHLCV columns"

        df = df.dropna(subset=needed)

        if len(df) < 60:
            return None, "Insufficient clean data"

        df = calculate_indicators(df)

        last = df.iloc[-1]

        price = float(last["Close"])
        ema20 = float(last["EMA20"])
        ema50 = float(last["EMA50"])
        rsi = float(last["RSI"])
        macd = float(last["MACD"])
        macd_signal = float(last["MACD_SIGNAL"])
        atr = float(last["ATR"])

        avg_volume = float(last["AVG_VOLUME"])
        avg_value = float(last["AVG_VALUE"])

        high20 = float(last["HIGH20"])
        volume = float(last["Volume"])

        values = [
            price, ema20, ema50, rsi,
            macd, macd_signal, atr,
            avg_volume, avg_value, high20
        ]

        if not all(np.isfinite(x) for x in values):
            return None, "Invalid indicator values"

        if price <= 0 or atr <= 0:
            return None, "Invalid price or ATR"

        # Liquidity filter:
        # Average daily traded value should be at least Rs 1 crore.
        if avg_value < 10_000_000:
            return None, "Low liquidity"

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

        if avg_volume > 0 and volume > avg_volume * 1.2:
            score += 1
            reasons.append("Volume confirmation")

        # Illustrative risk estimates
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
            "Avg Daily Value (₹)": round(avg_value, 0),
            "Reasons": ", ".join(reasons),
            "Date": str(df.index[-1].date())
        }, None

    except Exception as e:
        return None, str(e)[:150]


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.header("Scanner Settings")

scan_limit = st.sidebar.selectbox(
    "Maximum stocks to analyse",
    [25, 50, 100, 200],
    index=3
)

refresh = st.sidebar.button(
    "🔄 Scan Market Now",
    type="primary"
)

st.sidebar.caption(
    "Daily candles | Swing trading | 2–20 sessions"
)

st.sidebar.caption(
    "Liquidity filter: ₹1 crore average daily traded value"
)


# =====================================================
# SCAN MARKET
# =====================================================

if refresh or "scan_results" not in st.session_state:

    with st.spinner("Discovering stock universe..."):

        universe, discovery_error = discover_stocks()

    st.write(
        f"Discovered symbols: **{len(universe)}**"
    )

    if discovery_error:
        st.warning(
            "Yahoo discovery unavailable. "
            "Using curated fallback universe and any "
            "symbols successfully discovered."
        )

    selected = universe[:scan_limit]

    st.write(
        f"Stocks queued for analysis: **{len(selected)}**"
    )

    progress = st.progress(0)
    status = st.empty()

    results = []
    failures = []

    with ThreadPoolExecutor(max_workers=5) as executor:

        futures = {
            executor.submit(analyse_one, symbol): symbol
            for symbol in selected
        }

        total = len(futures)

        for i, future in enumerate(as_completed(futures)):

            symbol = futures[future]

            try:
                result, error = future.result()

                if result:
                    results.append(result)

                else:
                    failures.append({
                        "Stock": symbol,
                        "Reason": error or "No data"
                    })

            except Exception as e:

                failures.append({
                    "Stock": symbol,
                    "Reason": str(e)[:150]
                })

            progress.progress((i + 1) / total)

            status.write(
                f"Processed {i + 1} of {total} stocks | "
                f"Successful: {len(results)} | "
                f"Failed: {len(failures)}"
            )

    if results:

        result_df = pd.DataFrame(results)

        result_df = result_df.sort_values(
            ["Score", "RSI"],
            ascending=[False, True]
        )

        st.session_state.scan_results = result_df
        st.session_state.scan_failures = pd.DataFrame(failures)

        st.session_state.scan_date = datetime.now().strftime(
            "%d %b %Y, %I:%M %p"
        )

        st.session_state.scan_requested = len(selected)

    else:

        st.error(
            "No stocks could be analysed. "
            "Check data-provider availability and try again."
        )

        if failures:
            st.dataframe(
                pd.DataFrame(failures),
                use_container_width=True,
                hide_index=True
            )

        st.stop()


# =====================================================
# RESULTS
# =====================================================

if "scan_results" in st.session_state:

    result_df = st.session_state.scan_results

    failures_df = st.session_state.get(
        "scan_failures",
        pd.DataFrame()
    )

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

    # Scan statistics
    a, b, c, d = st.columns(4)

    a.metric(
        "Stocks Analysed",
        len(result_df)
    )

    b.metric(
        "Buy Candidates",
        len(buys)
    )

    c.metric(
        "Wait",
        len(waits)
    )

    d.metric(
        "Exit Watch",
        len(exits)
    )

    st.metric(
        "Failed / Filtered",
        len(failures_df)
    )

    st.divider()

    # =================================================
    # TOP OPPORTUNITIES
    # =================================================

    st.subheader("⭐ Top Swing Opportunities")

    if buys.empty:

        st.warning(
            "No strong BUY candidates found. "
            "Do not force a trade."
        )

    else:

        for _, row in buys.head(10).iterrows():

            with st.container(border=True):

                st.markdown(
                    f"### 🟢 {row['Stock']}"
                )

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

                st.caption(
                    "Data date: " + row["Date"]
                )

    st.divider()

    # =================================================
    # COMPLETE RESULTS
    # =================================================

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
        "Stop Loss", "Target 1", "Target 2",
        "Date"
    ]

    st.dataframe(
        display_df[columns_to_show],
        use_container_width=True,
        hide_index=True
    )

    csv = result_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download scan results",
        data=csv,
        file_name="marketmind_swing_scan.csv",
        mime="text/csv"
    )

    st.divider()

    # =================================================
    # FAILURE REPORT
    # =================================================

    st.subheader("⚠️ Data Quality Report")

    st.write(
        f"Successfully analysed: **{len(result_df)}**"
    )

    st.write(
        f"Failed or filtered: **{len(failures_df)}**"
    )

    if not failures_df.empty:

        with st.expander("View failed / filtered stocks"):

            st.dataframe(
                failures_df,
                use_container_width=True,
                hide_index=True
            )

    st.divider()

    # =================================================
    # STOCK EXPLANATION
    # =================================================

    st.subheader("🔍 Explain a Stock")

    selected_stock = st.selectbox(
        "Choose a stock",
        result_df["Stock"].tolist()
    )

    detail = result_df[
        result_df["Stock"] == selected_stock
    ].iloc[0]

    st.write("**Signal:**", detail["Signal"])

    st.write(
        "**Technical score:**",
        detail["Score"],
        "/6"
    )

    st.write("**RSI:**", detail["RSI"])

    st.write("**Reason:**", detail["Reasons"])

    st.write(
        "**Data date:**",
        detail["Date"]
    )

    st.write(
        "**Average daily traded value:**",
        f"₹{detail['Avg Daily Value (₹)']:,.0f}"
    )

    st.divider()

    # Data freshness warning
    latest_dates = pd.to_datetime(
        result_df["Date"],
        errors="coerce"
    )

    if not latest_dates.empty:

        newest_date = latest_dates.max()

        if pd.notna(newest_date):

            age_days = (
                pd.Timestamp.now().normalize()
                - newest_date.normalize()
            ).days

            if age_days > 4:

                st.error(
                    f"Data may be stale. Latest available "
                    f"daily candle is {age_days} calendar days old."
                )

            else:

                st.success(
                    f"Latest available daily candle: "
                    f"{newest_date.date()}"
                )


# =====================================================
# DISCLAIMER
# =====================================================

st.divider()

st.warning(
    "Important: MarketMind AI is an experimental research "
    "scanner. It does not guarantee complete NSE/BSE coverage. "
    "Yahoo Finance data can be delayed, incomplete or unavailable. "
    "Technical signals, entry zones, stop-losses and targets "
    "are formula-based estimates, not guaranteed future prices. "
    "Validate data and paper-test before risking real money."
)

st.caption(
    "MarketMind AI | NSE + BSE | Swing Trading Research"
)
