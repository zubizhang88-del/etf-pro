import hmac

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from datetime import date
import plotly.graph_objects as go
from plotly.subplots import make_subplots


st.set_page_config(page_title="ETF PRO", page_icon="📈", layout="wide")

def require_private_login():
    try:
        expected_password = str(st.secrets["APP_PASSWORD"])
    except Exception:
        st.error("ETF PRO 尚未设置私人登录密码。请到 Streamlit App Settings → Secrets 添加 APP_PASSWORD。")
        st.stop()

    if "etf_pro_authenticated" not in st.session_state:
        st.session_state.etf_pro_authenticated = False

    if not st.session_state.etf_pro_authenticated:
        st.title("ETF PRO 🔒")
        st.caption("Private access / 私人登录")
        entered = st.text_input("Password / 密码", type="password", key="login_password")

        if st.button("Login / 登录", use_container_width=True):
            if hmac.compare_digest(str(entered), expected_password):
                st.session_state.etf_pro_authenticated = True
                st.rerun()
            else:
                st.error("密码不正确 / Incorrect password")
        st.stop()

require_private_login()

st.markdown("""
<style>
.stApp {background:#0b1220;color:#e8eef8}
.block-container {max-width:1500px;padding-top:1rem}
[data-testid="stSidebar"] {background:#0f1829}
div[data-testid="stMetric"] {
    background:#121c2f;
    border:1px solid #263a5b;
    border-radius:14px;
    padding:10px;
}
</style>
""", unsafe_allow_html=True)


TICKERS = ["QQQ", "VOO", "SGOV"]
CSV_PATH = Path("transactions.csv")
WATCHLIST_PATH = Path("watchlist.csv")
TX_COLUMNS = ["Date","Ticker","Side","Price","Shares","Amount","Note"]

def load_watchlist():
    if WATCHLIST_PATH.exists():
        try:
            w = pd.read_csv(WATCHLIST_PATH)
            if "Ticker" in w.columns:
                vals = [str(x).upper().strip() for x in w["Ticker"].dropna().tolist()]
                return list(dict.fromkeys([x for x in vals if x]))
        except Exception:
            pass
    return ["QQQ", "VOO", "SGOV"]

def save_watchlist(items):
    clean = list(dict.fromkeys([str(x).upper().strip() for x in items if str(x).strip()]))
    pd.DataFrame({"Ticker": clean}).to_csv(WATCHLIST_PATH, index=False)

def normalize_transactions(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=TX_COLUMNS)
    out = df.copy()
    for c in TX_COLUMNS:
        if c not in out.columns:
            out[c] = "" if c in ["Date","Ticker","Side","Note"] else 0.0
    out = out[TX_COLUMNS]
    out["Ticker"] = out["Ticker"].astype(str).str.upper().str.strip()
    out["Side"] = out["Side"].astype(str).str.upper().str.strip()
    for c in ["Price","Shares","Amount"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out

def load_transactions():
    if CSV_PATH.exists():
        try:
            return normalize_transactions(pd.read_csv(CSV_PATH))
        except Exception:
            return pd.DataFrame(columns=TX_COLUMNS)
    return pd.DataFrame(columns=TX_COLUMNS)

def save_transactions(df):
    normalize_transactions(df).to_csv(CSV_PATH, index=False)

def calculate_positions_fifo(tx_df, price_map):
    rows = []
    if tx_df.empty:
        return pd.DataFrame(columns=[
            "Ticker","Shares","Average Cost","Open Cost","Current Price",
            "Current Value","Unrealized P&L","Unrealized %","Realized P&L","Total P&L"
        ])

    for ticker in sorted(tx_df["Ticker"].dropna().unique()):
        tdf = tx_df[tx_df["Ticker"] == ticker].copy()
        tdf = tdf.sort_values(["Date"]).reset_index(drop=True)

        lots = []
        realized = 0.0

        for _, r in tdf.iterrows():
            side = str(r["Side"]).upper()
            shares = float(r["Shares"])
            price = float(r["Price"])

            if side == "BUY":
                lots.append([shares, price])

            elif side == "SELL":
                remaining = shares
                while remaining > 1e-12 and lots:
                    lot_shares, lot_price = lots[0]
                    used = min(remaining, lot_shares)
                    realized += used * (price - lot_price)
                    lot_shares -= used
                    remaining -= used
                    if lot_shares <= 1e-12:
                        lots.pop(0)
                    else:
                        lots[0][0] = lot_shares

        shares_left = sum(x[0] for x in lots)
        open_cost = sum(x[0] * x[1] for x in lots)
        avg_cost = open_cost / shares_left if shares_left > 0 else 0.0
        cur = float(price_map.get(ticker, np.nan))
        cur_val = shares_left * cur if pd.notna(cur) else np.nan
        unreal = cur_val - open_cost if pd.notna(cur_val) else np.nan
        unreal_pct = unreal / open_cost * 100 if open_cost > 0 and pd.notna(unreal) else 0.0
        total_pnl = realized + (unreal if pd.notna(unreal) else 0.0)

        rows.append({
            "Ticker": ticker,
            "Shares": shares_left,
            "Average Cost": avg_cost,
            "Open Cost": open_cost,
            "Current Price": cur,
            "Current Value": cur_val,
            "Unrealized P&L": unreal,
            "Unrealized %": unreal_pct,
            "Realized P&L": realized,
            "Total P&L": total_pnl
        })

    return pd.DataFrame(rows)
LANG = st.sidebar.radio("语言 / Language", ["中文", "English"], horizontal=True)
if st.sidebar.button("Logout / 退出登录"):
    st.session_state.etf_pro_authenticated = False
    st.rerun()

def tx(cn, en):
    return cn if LANG == "中文" else en

@st.cache_data(ttl=900, show_spinner=False)
def load_daily(ticker):
    # Use the simplest yfinance call for broad compatibility.
    df = yf.download(
        ticker,
        period="5y",
        interval="1d",
        progress=False,
        auto_adjust=False,
        actions=True,
        threads=False,
    )
    if df is None or df.empty:
        raise ValueError(f"No market data for {ticker}")

    # yfinance can return MultiIndex columns on some versions.
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        else:
            df.columns = [c[0] for c in df.columns]

    df = df.copy()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    if "Dividends" not in df.columns:
        df["Dividends"] = 0.0
    return df

def resample_ohlc(df, tf):
    if tf == "D":
        return df.copy()

    rule = "W-FRI" if tf == "W" else "M"
    out = pd.DataFrame({
        "Open": df["Open"].resample(rule).first(),
        "High": df["High"].resample(rule).max(),
        "Low": df["Low"].resample(rule).min(),
        "Close": df["Close"].resample(rule).last(),
        "Adj Close": df["Adj Close"].resample(rule).last(),
        "Volume": df["Volume"].resample(rule).sum(),
        "Dividends": df["Dividends"].resample(rule).sum(),
    })
    return out.dropna(subset=["Open", "High", "Low", "Close"])

def add_indicators(df):
    x = df.copy()

    for n in [5, 10, 20, 60]:
        x[f"EXPMA{n}"] = x["Close"].ewm(span=n, adjust=False).mean()

    ema12 = x["Close"].ewm(span=12, adjust=False).mean()
    ema26 = x["Close"].ewm(span=26, adjust=False).mean()
    x["DIFF"] = ema12 - ema26
    x["DEA"] = x["DIFF"].ewm(span=9, adjust=False).mean()
    x["MACD_HIST"] = (x["DIFF"] - x["DEA"]) * 2

    delta = x["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["RSI14"] = 100 - (100 / (1 + rs))

    x["VOL20"] = x["Volume"].rolling(20).mean()

    # Bollinger Bands (20, 2)
    x["BOLL_MID"] = x["Close"].rolling(20).mean()
    boll_std = x["Close"].rolling(20).std()
    x["BOLL_UPPER"] = x["BOLL_MID"] + 2 * boll_std
    x["BOLL_LOWER"] = x["BOLL_MID"] - 2 * boll_std
    x["BOLL_WIDTH"] = (x["BOLL_UPPER"] - x["BOLL_LOWER"]) / x["BOLL_MID"]

    x["CROSS"] = 0
    gold = (x["DIFF"] > x["DEA"]) & (x["DIFF"].shift(1) <= x["DEA"].shift(1))
    death = (x["DIFF"] < x["DEA"]) & (x["DIFF"].shift(1) >= x["DEA"].shift(1))
    x.loc[gold, "CROSS"] = 1
    x.loc[death, "CROSS"] = -1

    return x

def signal_summary(df):
    z = add_indicators(df)
    r = z.iloc[-1]

    score = 50
    reasons = []

    if r["Close"] > r["EXPMA20"] > r["EXPMA60"]:
        score += 20
        reasons.append(tx("价格位于EXPMA20和60上方", "Price above EXPMA20 and EXPMA60"))
    elif r["Close"] < r["EXPMA20"] < r["EXPMA60"]:
        score -= 20
        reasons.append(tx("价格位于EXPMA20和60下方", "Price below EXPMA20 and EXPMA60"))
    else:
        reasons.append(tx("EXPMA处于混合/震荡状态", "EXPMA setup is mixed"))

    if r["DIFF"] > r["DEA"]:
        score += 15
        reasons.append("MACD: DIFF > DEA")
    else:
        score -= 15
        reasons.append("MACD: DIFF < DEA")

    rsi = r["RSI14"]
    if pd.notna(rsi):
        if 50 <= rsi < 70:
            score += 10
        elif 30 < rsi < 50:
            score -= 5
        elif rsi >= 70:
            score -= 5
        elif rsi <= 30:
            score += 5

    if pd.notna(r["VOL20"]) and r["Volume"] > r["VOL20"]:
        if z["Close"].iloc[-1] > z["Close"].iloc[-2]:
            score += 5
            reasons.append(tx("放量上涨", "Price up on above-average volume"))
        else:
            score -= 5
            reasons.append(tx("放量下跌", "Price down on above-average volume"))

    if pd.notna(r.get("BOLL_UPPER", np.nan)) and pd.notna(r.get("BOLL_LOWER", np.nan)):
        if r["Close"] > r["BOLL_UPPER"]:
            score -= 5
            reasons.append(tx("BOLL：价格突破上轨，短线偏热", "BOLL: price above upper band; short-term stretched"))
        elif r["Close"] < r["BOLL_LOWER"]:
            score += 5
            reasons.append(tx("BOLL：价格跌破下轨，可能超跌", "BOLL: price below lower band; possible oversold"))
        elif r["Close"] > r["BOLL_MID"]:
            score += 5
            reasons.append(tx("BOLL：价格位于中轨上方", "BOLL: price above midline"))
        else:
            score -= 5
            reasons.append(tx("BOLL：价格位于中轨下方", "BOLL: price below midline"))

    score = int(np.clip(score, 0, 100))

    if score >= 70:
        action = tx("可以买（技术面偏强）", "Buy zone (technical strength)")
    elif score >= 50:
        action = tx("先观察 / 小仓位", "Wait / small position")
    else:
        action = tx("先不要买", "Do not buy yet")

    return score, action, reasons, z

def technical_chart(z, ticker):
    latest = z.iloc[-1]
    macd_state = tx("多头 / DIFF>DEA", "Bullish / DIFF>DEA") if latest["DIFF"] > latest["DEA"] else tx("空头 / DIFF<DEA", "Bearish / DIFF<DEA")
    macd_title = (
        f"MACD (12,26,9) · DIFF {latest['DIFF']:.3f} · "
        f"DEA {latest['DEA']:.3f} · HIST {latest['MACD_HIST']:.3f} · {macd_state}"
    )

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        row_heights=[0.52, 0.14, 0.21, 0.13],
        vertical_spacing=0.045,
        subplot_titles=(
            "K线 + EXPMA 5 / 10 / 20 / 60 + BOLL",
            "成交量 / Volume",
            macd_title,
            "RSI14 · 70超买 / 30超卖"
        )
    )

    fig.add_trace(
        go.Candlestick(
            x=z.index, open=z["Open"], high=z["High"], low=z["Low"], close=z["Close"],
            name=ticker,
            increasing_line_color="#42d3a7",
            decreasing_line_color="#ff6b7a"
        ),
        row=1, col=1
    )

    colors = {5:"#f4c95d", 10:"#66a6ff", 20:"#d76fff", 60:"#9aa7b8"}
    for n in [5, 10, 20, 60]:
        fig.add_trace(
            go.Scatter(
                x=z.index, y=z[f"EXPMA{n}"],
                mode="lines", name=f"EXPMA{n}",
                line=dict(width=1.4, color=colors[n])
            ),
            row=1, col=1
        )

    # Bollinger Bands (20, 2)
    fig.add_trace(
        go.Scatter(
            x=z.index, y=z["BOLL_UPPER"],
            mode="lines", name="BOLL Upper",
            line=dict(width=1.1, color="#7dd3fc", dash="dot")
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=z.index, y=z["BOLL_MID"],
            mode="lines", name="BOLL Mid",
            line=dict(width=1.1, color="#94a3b8", dash="dash")
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=z.index, y=z["BOLL_LOWER"],
            mode="lines", name="BOLL Lower",
            line=dict(width=1.1, color="#7dd3fc", dash="dot")
        ),
        row=1, col=1
    )

    vol_colors = np.where(z["Close"] >= z["Open"], "#42d3a7", "#ff6b7a")
    fig.add_trace(
        go.Bar(x=z.index, y=z["Volume"], name="Volume", marker_color=vol_colors),
        row=2, col=1
    )

    macd_colors = np.where(z["MACD_HIST"] >= 0, "#42d3a7", "#ff6b7a")
    fig.add_trace(
        go.Bar(x=z.index, y=z["MACD_HIST"], name="MACD Hist", marker_color=macd_colors),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(x=z.index, y=z["DIFF"], name="DIFF", line=dict(color="#67a7ff")),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(x=z.index, y=z["DEA"], name="DEA", line=dict(color="#f4c95d")),
        row=3, col=1
    )

    crosses = z[z["CROSS"] != 0]
    gold = crosses[crosses["CROSS"] == 1]
    death = crosses[crosses["CROSS"] == -1]

    fig.add_trace(
        go.Scatter(
            x=gold.index, y=gold["DIFF"],
            mode="markers+text", text=["金叉"] * len(gold),
            textposition="top center",
            marker=dict(size=9, color="#42d3a7"),
            name="金叉"
        ),
        row=3, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=death.index, y=death["DIFF"],
            mode="markers+text", text=["死叉"] * len(death),
            textposition="bottom center",
            marker=dict(size=9, color="#ff6b7a"),
            name="死叉"
        ),
        row=3, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=z.index, y=z["RSI14"], name="RSI14",
            line=dict(color="#b99cff")
        ),
        row=4, col=1
    )
    fig.add_hline(y=70, line_dash="dot", line_color="#777", row=4, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#777", row=4, col=1)

    fig.update_layout(
        height=940,
        template="plotly_dark",
        paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h"),
        margin=dict(l=10, r=10, t=55, b=10)
    )
    # Make each section title clearly visible.
    for ann in fig.layout.annotations:
        ann.font = dict(size=15, color="#ffffff")
        ann.xanchor = "left"
        ann.x = 0.01
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    fig.update_yaxes(title_text="RSI", row=4, col=1)
    return fig

def period_filter(df, label):
    days = {"1M":31, "3M":92, "6M":184, "1Y":366, "2Y":732, "5Y":3650}[label]
    cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=days)
    return df[df.index >= cutoff].copy()


def comprehensive_card(z):
    r = z.iloc[-1]
    points = []

    if r["Close"] > r["EXPMA20"] > r["EXPMA60"]:
        expma_text = tx("EXPMA偏强：价格在EXPMA20和60上方", "EXPMA bullish: price is above EXPMA20 and 60")
        expma_bias = 1
    elif r["Close"] < r["EXPMA20"] < r["EXPMA60"]:
        expma_text = tx("EXPMA偏弱：价格在EXPMA20和60下方", "EXPMA bearish: price is below EXPMA20 and 60")
        expma_bias = -1
    else:
        expma_text = tx("EXPMA震荡：均线结构未统一", "EXPMA mixed: trend alignment is unclear")
        expma_bias = 0
    points.append(expma_text)

    if r["DIFF"] > r["DEA"]:
        macd_text = tx("MACD偏强：DIFF在DEA上方", "MACD bullish: DIFF is above DEA")
        macd_bias = 1
    else:
        macd_text = tx("MACD偏弱：DIFF在DEA下方", "MACD bearish: DIFF is below DEA")
        macd_bias = -1
    points.append(macd_text)

    rsi = r["RSI14"]
    if pd.isna(rsi):
        rsi_text = tx("RSI数据不足", "RSI unavailable")
        rsi_bias = 0
    elif rsi >= 70:
        rsi_text = tx(f"RSI {rsi:.1f}：偏热 / 超买", f"RSI {rsi:.1f}: overbought")
        rsi_bias = -1
    elif rsi <= 30:
        rsi_text = tx(f"RSI {rsi:.1f}：偏冷 / 超卖", f"RSI {rsi:.1f}: oversold")
        rsi_bias = 1
    elif rsi >= 50:
        rsi_text = tx(f"RSI {rsi:.1f}：中性偏强", f"RSI {rsi:.1f}: neutral-bullish")
        rsi_bias = 1
    else:
        rsi_text = tx(f"RSI {rsi:.1f}：中性偏弱", f"RSI {rsi:.1f}: neutral-bearish")
        rsi_bias = -1
    points.append(rsi_text)

    if pd.notna(r.get("BOLL_UPPER", np.nan)) and pd.notna(r.get("BOLL_LOWER", np.nan)):
        if r["Close"] > r["BOLL_UPPER"]:
            boll_text = tx("BOLL：价格在上轨上方，短线偏热", "BOLL: price above upper band; short-term stretched")
            boll_bias = -1
        elif r["Close"] < r["BOLL_LOWER"]:
            boll_text = tx("BOLL：价格在下轨下方，可能超跌", "BOLL: price below lower band; possible oversold condition")
            boll_bias = 1
        elif r["Close"] > r["BOLL_MID"]:
            boll_text = tx("BOLL：价格位于中轨上方", "BOLL: price is above midline")
            boll_bias = 1
        else:
            boll_text = tx("BOLL：价格位于中轨下方", "BOLL: price is below midline")
            boll_bias = -1
    else:
        boll_text = tx("BOLL数据不足", "BOLL unavailable")
        boll_bias = 0
    points.append(boll_text)

    if pd.notna(r["VOL20"]) and r["Volume"] > r["VOL20"]:
        if z["Close"].iloc[-1] >= z["Close"].iloc[-2]:
            vol_text = tx("成交量：放量上涨", "Volume: price up on above-average volume")
            vol_bias = 1
        else:
            vol_text = tx("成交量：放量下跌", "Volume: price down on above-average volume")
            vol_bias = -1
    else:
        vol_text = tx("成交量：没有明显放量", "Volume: no major volume expansion")
        vol_bias = 0
    points.append(vol_text)

    total = expma_bias + macd_bias + rsi_bias + boll_bias + vol_bias
    if total >= 3:
        headline = tx("综合判断：偏强", "Overall view: Bullish")
        tone = "success"
    elif total <= -3:
        headline = tx("综合判断：偏弱", "Overall view: Bearish")
        tone = "warning"
    else:
        headline = tx("综合判断：中性 / 等待确认", "Overall view: Neutral / Wait for confirmation")
        tone = "info"

    return headline, points, tone


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ticker_news(ticker, count=8):
    """Latest Yahoo Finance news via yfinance; structure varies by version."""
    items = yf.Ticker(ticker).get_news(count=count, tab="news")
    out = []
    for item in items or []:
        content = item.get("content", item) if isinstance(item, dict) else {}
        title = content.get("title") or content.get("headline") or ""
        summary = content.get("summary") or content.get("description") or ""
        provider = content.get("provider") or {}
        if isinstance(provider, dict):
            source = provider.get("displayName") or provider.get("name") or ""
        else:
            source = str(provider or "")
        pub = content.get("pubDate") or content.get("displayTime") or content.get("providerPublishTime")
        url = ""
        for key in ["canonicalUrl", "clickThroughUrl"]:
            obj = content.get(key)
            if isinstance(obj, dict) and obj.get("url"):
                url = obj["url"]
                break
        if not url:
            url = content.get("link") or content.get("url") or ""
        if title:
            out.append({
                "title": str(title),
                "summary": str(summary),
                "source": str(source),
                "published": pub,
                "url": str(url),
            })
    return out

def classify_news_impact(title, summary=""):
    """Rule-based impact label. This is a heuristic, not causal proof."""
    text = f"{title} {summary}".lower()

    positive = [
        "beat", "beats", "surge", "record", "upgrade", "raises guidance",
        "strong demand", "profit rises", "revenue rises", "approval",
        "partnership", "buyback", "dividend increase", "rate cut", "cuts rates",
        "降息", "上调评级", "超预期", "增长", "创新高", "回购", "提高指引"
    ]
    negative = [
        "miss", "misses", "downgrade", "cuts guidance", "investigation",
        "lawsuit", "recall", "layoff", "weak demand", "profit falls",
        "revenue falls", "rate hike", "raises rates", "inflation rises",
        "下调评级", "不及预期", "调查", "诉讼", "裁员", "需求疲软", "加息"
    ]

    pos = sum(1 for k in positive if k in text)
    neg = sum(1 for k in negative if k in text)

    if pos > neg:
        label = tx("可能偏利好", "Potentially positive")
    elif neg > pos:
        label = tx("可能偏利空", "Potentially negative")
    else:
        label = tx("中性 / 影响待确认", "Neutral / impact unclear")

    factors = []
    factor_map = [
        (["fed", "rate", "yield", "treasury", "inflation", "cpi", "利率", "美联储", "通胀", "国债"], tx("利率 / 宏观", "Rates / macro")),
        (["earnings", "revenue", "profit", "eps", "guidance", "财报", "营收", "利润", "指引"], tx("财报 / 盈利", "Earnings")),
        (["ai", "chip", "semiconductor", "cloud", "人工智能", "芯片", "云"], tx("科技 / AI", "Tech / AI")),
        (["regulation", "antitrust", "lawsuit", "investigation", "监管", "反垄断", "诉讼", "调查"], tx("监管 / 法律", "Regulation / legal")),
        (["dividend", "buyback", "分红", "回购"], tx("股东回报", "Shareholder returns")),
        (["oil", "energy", "geopolitical", "war", "tariff", "关税", "战争", "地缘"], tx("外部风险", "External risk")),
    ]
    for keys, name in factor_map:
        if any(k in text for k in keys):
            factors.append(name)
    if not factors:
        factors = [tx("公司 / 市场情绪", "Company / market sentiment")]

    return label, "、".join(factors)

def format_news_time(value):
    if value is None or value == "":
        return ""
    try:
        if isinstance(value, (int, float, np.integer, np.floating)):
            ts = pd.to_datetime(value, unit="s", utc=True)
        else:
            ts = pd.to_datetime(value, utc=True)
        return ts.tz_convert("America/Los_Angeles").strftime("%Y-%m-%d %H:%M PT")
    except Exception:
        return str(value)

# Load market data safely.
data = {}
for t in TICKERS:
    try:
        data[t] = load_daily(t)
    except Exception as e:
        st.error(f"{t}: {e}")

if not data:
    st.stop()

if "watchlist" not in st.session_state:
    st.session_state.watchlist = load_watchlist()

st.title("ETF PRO")
st.caption(tx(
    "QQQ / VOO / SGOV · 日K / 周K / 月K · EXPMA · MACD · RSI · 持仓盈亏",
    "QQQ / VOO / SGOV · Daily / Weekly / Monthly · EXPMA · MACD · RSI · Holdings P&L"
))

tabs = st.tabs([
    tx("总览", "Overview"),
    tx("技术分析", "Technical"),
    tx("买入信号", "Buy Signal"),
    tx("我的持仓", "Holdings"),
    tx("对比", "Compare"),
    tx("分红", "Dividends"),
])

with tabs[0]:
    st.markdown("### " + tx("我的自选股","My Watchlist"))
    wc1, wc2 = st.columns([3,1])
    new_watch = wc1.text_input(
        tx("添加股票代码，例如 AAPL / NVDA / TSLA","Add ticker, e.g. AAPL / NVDA / TSLA"),
        key="watch_add"
    ).upper().strip()

    if wc2.button(tx("加入自选","Add"), use_container_width=True):
        if new_watch:
            try:
                _ = load_daily(new_watch)
                if new_watch not in st.session_state.watchlist:
                    st.session_state.watchlist.append(new_watch)
                    save_watchlist(st.session_state.watchlist)
                    st.success(tx(f"已加入 {new_watch}", f"Added {new_watch}"))
                else:
                    st.info(tx("这个股票已经在自选里。","Ticker is already in your watchlist."))
            except Exception:
                st.error(tx("无法读取这个股票代码，请检查代码。","Could not load this ticker. Please check the symbol."))

    watch_rows = []
    for wt in st.session_state.watchlist:
        try:
            wd = load_daily(wt)
            last = float(wd["Close"].iloc[-1])
            prev = float(wd["Close"].iloc[-2])
            change = (last / prev - 1) * 100
            watch_rows.append({
                "Ticker": wt,
                tx("最新价","Last"): last,
                tx("日涨跌 %","Daily %"): change,
                tx("日期","Date"): str(wd.index[-1].date())
            })
        except Exception:
            watch_rows.append({
                "Ticker": wt,
                tx("最新价","Last"): np.nan,
                tx("日涨跌 %","Daily %"): np.nan,
                tx("日期","Date"): "N/A"
            })

    if watch_rows:
        st.dataframe(pd.DataFrame(watch_rows), use_container_width=True)

        remove_watch = st.selectbox(
            tx("删除自选股票（可选）","Remove ticker (optional)"),
            ["—"] + st.session_state.watchlist,
            key="watch_remove"
        )
        if remove_watch != "—" and st.button(tx("删除所选股票","Remove selected ticker")):
            st.session_state.watchlist = [x for x in st.session_state.watchlist if x != remove_watch]
            save_watchlist(st.session_state.watchlist)
            st.rerun()

    st.caption(tx(
        "自选股会保存到 watchlist.csv。你以后可以自己添加更多股票，不需要改代码。",
        "Watchlist is saved to watchlist.csv. You can add more stocks anytime without changing code."
    ))
    st.divider()
    cols = st.columns(3)
    for i, t in enumerate(TICKERS):
        if t not in data:
            continue
        d = data[t]
        last = float(d["Close"].iloc[-1])
        prev = float(d["Close"].iloc[-2])
        cols[i].metric(t, f"${last:,.2f}", f"{(last/prev - 1)*100:+.2f}%")
        cols[i].caption(str(d.index[-1].date()))

with tabs[1]:
    c1,c2,c3 = st.columns([1.3,1,1])
    with c1:
        ticker = st.text_input(
            tx("股票代码 / ETF","Ticker"),
            value="QQQ",
            key="tech_ticker"
        ).upper().strip()
    with c2:
        tf_label = st.selectbox(tx("K线周期","Timeframe"), [tx("日K","Daily"), tx("周K","Weekly"), tx("月K","Monthly")])
        tf_map = {tx("日K","Daily"):"D", tx("周K","Weekly"):"W", tx("月K","Monthly"):"M"}
    with c3:
        rlabel = st.selectbox(
            tx("时间范围","Range"),
            ["30D","90D","6M","1Y","2Y","5Y"],
            index=1
        )

    try:
        base_all = load_daily(ticker)
        if rlabel == "30D":
            base = base_all.tail(30)
        elif rlabel == "90D":
            base = base_all.tail(90)
        else:
            days_map = {"6M":184, "1Y":366, "2Y":732, "5Y":3650}
            cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=days_map[rlabel])
            base = base_all[base_all.index >= cutoff].copy()

        tf = tf_map[tf_label]
        chart_df = resample_ohlc(base, tf)
        ind = add_indicators(chart_df)
        fig = technical_chart(ind, ticker)

        st.markdown(
            tx(
                "**图表结构：** 上面 = K线 + EXPMA；中间 = 成交量；再下面 = MACD；最下面 = RSI。",
                "**Chart layout:** Top = Candles + EXPMA; middle = Volume; below = MACD; bottom = RSI."
            )
        )
        st.plotly_chart(fig, use_container_width=True)

        last = ind.iloc[-1]
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("EXPMA20", f"{last['EXPMA20']:.2f}")
        c2.metric("RSI14", f"{last['RSI14']:.2f}" if pd.notna(last["RSI14"]) else "N/A")
        c3.metric("DIFF / DEA", f"{last['DIFF']:.2f} / {last['DEA']:.2f}")
        c4.metric("MACD Hist", f"{last['MACD_HIST']:.2f}")

        crosses = ind[ind["CROSS"] != 0]
        if not crosses.empty:
            last_cross = crosses.iloc[-1]
            last_cross_date = crosses.index[-1]
            cross_text = tx("金叉","Golden Cross") if int(last_cross["CROSS"]) == 1 else tx("死叉","Death Cross")
            st.info(f"{tx('最近交叉','Latest cross')}: {cross_text} · {last_cross_date.date()}")

        st.markdown("### " + tx("综合解释卡","Comprehensive Interpretation"))
        headline, explanation_points, tone = comprehensive_card(ind)
        if tone == "success":
            st.success(headline)
        elif tone == "warning":
            st.warning(headline)
        else:
            st.info(headline)

        for p in explanation_points:
            st.write("• " + p)

        st.caption(tx(
            "综合解释卡只是把多个技术指标放在一起说明，不代表保证上涨或下跌。",
            "This card summarizes several technical indicators; it does not guarantee future price direction."
        ))


        st.markdown("### " + tx("每日事件 / 新闻影响","Daily Events / News Impact"))
        st.caption(tx(
            "下面使用 Yahoo Finance 最新新闻，并用规则做“可能影响”分类。它是辅助判断，不代表新闻一定导致股价涨跌。",
            "Latest Yahoo Finance news with a rule-based potential-impact label. This is context, not proof that a headline caused the price move."
        ))

        try:
            news_items = fetch_ticker_news(ticker, count=8)
            if news_items:
                today_close = float(base_all["Close"].iloc[-1])
                prev_close = float(base_all["Close"].iloc[-2])
                day_move = (today_close / prev_close - 1) * 100 if prev_close else 0.0

                n1, n2 = st.columns(2)
                n1.metric(tx("最新收盘价","Latest close"), f"${today_close:,.2f}")
                n2.metric(tx("最近交易日涨跌","Latest day move"), f"{day_move:+.2f}%")

                for article in news_items[:6]:
                    impact, factors = classify_news_impact(article["title"], article["summary"])
                    when = format_news_time(article["published"])
                    with st.expander(f"{impact} · {article['title']}"):
                        if when:
                            st.caption(f"{when} · {article['source']}")
                        elif article["source"]:
                            st.caption(article["source"])
                        st.write(f"**{tx('可能影响','Potential impact')}：** {impact}")
                        st.write(f"**{tx('主要影响因素','Main factor')}：** {factors}")
                        if article["summary"]:
                            st.write(article["summary"][:500])
                        if article["url"]:
                            st.link_button(tx("打开新闻","Open article"), article["url"])
            else:
                st.info(tx("暂时没有读取到这只股票的最新新闻。","No recent news was returned for this ticker."))
        except Exception as news_error:
            st.info(tx("新闻暂时无法读取，但技术分析仍可正常使用。","News is temporarily unavailable; technical analysis still works."))
            st.caption(str(news_error))

    except Exception as e:
        st.error(tx("找不到这个股票代码，或行情暂时无法读取。","Ticker not found or market data unavailable."))
        st.caption(str(e))

with tabs[2]:
    st.markdown("### " + tx("买入信号","Buy Signals"))
    st.caption(tx(
        "这里会自动读取“我的自选股”。你在首页加入的新股票，会自动出现在这里。",
        "This page automatically uses My Watchlist. Any ticker you add on the Overview page will appear here."
    ))

    signal_tickers = list(dict.fromkeys(st.session_state.watchlist))

    if not signal_tickers:
        st.info(tx("你的自选股还是空的。先去“总览”添加股票。","Your watchlist is empty. Add tickers on the Overview page first."))
    else:
        selected_signal = st.multiselect(
            tx("选择要分析的股票","Choose tickers to analyze"),
            signal_tickers,
            default=signal_tickers[:min(6, len(signal_tickers))]
        )

        for t in selected_signal:
            try:
                d = load_daily(t)
                score, action, reasons, z = signal_summary(d.tail(260))

                st.markdown(f"#### {t}")
                c1,c2,c3,c4 = st.columns([1,1.4,1,1])

                c1.metric(tx("技术评分","Score"), f"{score}/100")
                c2.metric(tx("状态","Status"), action)

                last = z.iloc[-1]
                rsi_text = f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "N/A"
                c3.metric("RSI14", rsi_text)
                c4.metric("MACD", f"{last['MACD_HIST']:.2f}")

                reason_text = " · ".join(reasons[:4])
                if reason_text:
                    st.caption(reason_text)

                crosses = z[z["CROSS"] != 0]
                if not crosses.empty:
                    last_cross = crosses.iloc[-1]
                    last_cross_date = crosses.index[-1]
                    cross_text = tx("金叉","Golden Cross") if int(last_cross["CROSS"]) == 1 else tx("死叉","Death Cross")
                    st.write(f"**{tx('最近交叉','Latest cross')}：** {cross_text} · {last_cross_date.date()}")

                st.divider()

            except Exception as e:
                st.warning(f"{t}: {tx('暂时无法读取或分析','Unable to load/analyze right now')}")
                st.caption(str(e))

with tabs[3]:
    st.markdown("### " + tx("我的持仓","My Holdings"))
    st.caption(tx(
        "保留原来的持仓页面，只增加：任意股票、买入/卖出、已实现/未实现盈亏、CSV自动保存。",
        "Same holdings page, now with any ticker, buy/sell, realized/unrealized P&L, and CSV auto-save."
    ))

    if "transactions" not in st.session_state:
        st.session_state.transactions = load_transactions()

    tx_df = normalize_transactions(st.session_state.transactions)

    # Add transaction
    with st.expander(tx("➕ 新增一笔交易","➕ Add transaction"), expanded=True):
        a,b,c,d = st.columns(4)
        trade_ticker = a.text_input("Ticker", value="QQQ", key="trade_ticker").upper().strip()
        trade_date = b.date_input(tx("交易日期","Trade date"), value=date.today(), key="trade_date")
        side_label = c.radio(tx("方向","Side"), [tx("买入","BUY"), tx("卖出","SELL")], horizontal=True)
        side = "BUY" if side_label == tx("买入","BUY") else "SELL"
        price = d.number_input(tx("成交价格","Trade price"), min_value=0.0, step=0.01, key="trade_price")

        e,f,g = st.columns(3)
        input_mode = e.radio(
            tx("录入方式","Input mode"),
            [tx("按金额","By amount"), tx("按股数","By shares")],
            horizontal=True
        )

        if input_mode == tx("按金额","By amount"):
            amount = f.number_input(tx("成交金额","Trade amount"), min_value=0.0, step=50.0, key="trade_amount")
            shares = amount / price if price > 0 else 0.0
            g.metric(tx("自动换算股数","Calculated shares"), f"{shares:.6f}")
        else:
            shares = f.number_input(tx("股数","Shares"), min_value=0.0, step=0.01, key="trade_shares")
            amount = shares * price
            g.metric(tx("自动换算金额","Calculated amount"), f"${amount:,.2f}")

        note = st.text_input(tx("备注（可选）","Note (optional)"), key="trade_note")

        if st.button(tx("保存这笔交易","Save transaction"), use_container_width=True):
            if not trade_ticker or price <= 0 or shares <= 0:
                st.warning(tx("请输入有效的股票代码、价格和金额/股数。","Enter a valid ticker, price and amount/shares."))
            else:
                new_row = pd.DataFrame([{
                    "Date": str(trade_date),
                    "Ticker": trade_ticker,
                    "Side": side,
                    "Price": float(price),
                    "Shares": float(shares),
                    "Amount": float(amount),
                    "Note": note
                }])
                tx_df = pd.concat([tx_df, new_row], ignore_index=True)
                tx_df = normalize_transactions(tx_df)
                st.session_state.transactions = tx_df
                save_transactions(tx_df)
                st.success(tx("已保存。transactions.csv 已自动更新。","Saved. transactions.csv was updated."))

    # Restore from CSV
    uploaded = st.file_uploader(
        tx("导入 transactions.csv（恢复记录）","Import transactions.csv (restore)"),
        type=["csv"],
        key="tx_restore"
    )
    if uploaded is not None:
        try:
            imported = normalize_transactions(pd.read_csv(uploaded))
            st.session_state.transactions = imported
            save_transactions(imported)
            tx_df = imported
            st.success(tx("CSV 已导入。","CSV imported."))
        except Exception as e:
            st.error(str(e))

    st.markdown("### " + tx("交易记录","Transaction History"))
    tx_df = normalize_transactions(st.session_state.transactions)

    if tx_df.empty:
        st.info(tx(
            "还没有交易记录。可以先录入你现有的 SGOV、QQQ、VOO，也可以输入其他股票。",
            "No transactions yet. Add SGOV, QQQ, VOO, or any other ticker."
        ))
    else:
        st.dataframe(tx_df, use_container_width=True)
        st.download_button(
            tx("下载 CSV 备份","Download CSV backup"),
            tx_df.to_csv(index=False).encode(),
            file_name="transactions.csv",
            mime="text/csv"
        )

        delete_idx = st.selectbox(
            tx("删除某一笔（可选）","Delete one transaction (optional)"),
            ["—"] + [f"{i}: {r['Date']} {r['Ticker']} {r['Side']} {r['Shares']:.4f}" for i,r in tx_df.iterrows()],
            key="delete_tx"
        )
        if delete_idx != "—" and st.button(tx("删除所选记录","Delete selected transaction")):
            idx = int(delete_idx.split(":")[0])
            tx_df = tx_df.drop(index=idx).reset_index(drop=True)
            st.session_state.transactions = tx_df
            save_transactions(tx_df)
            st.rerun()

    # Current positions
    st.markdown("### " + tx("当前持仓汇总","Current Holdings Summary"))

    tickers = sorted(set(tx_df["Ticker"])) if not tx_df.empty else []
    price_map = {}
    for t in tickers:
        try:
            h = load_daily(t)
            price_map[t] = float(h["Close"].iloc[-1])
        except Exception:
            price_map[t] = np.nan

    positions = calculate_positions_fifo(tx_df, price_map)

    if positions.empty:
        st.caption(tx("先添加交易记录。","Add transactions first."))
    else:
        st.dataframe(positions, use_container_width=True)

        total_open_cost = positions["Open Cost"].fillna(0).sum()
        total_value = positions["Current Value"].fillna(0).sum()
        total_unreal = positions["Unrealized P&L"].fillna(0).sum()
        total_real = positions["Realized P&L"].fillna(0).sum()
        total_pnl = positions["Total P&L"].fillna(0).sum()

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric(tx("剩余持仓成本","Open Cost"), f"${total_open_cost:,.2f}")
        c2.metric(tx("当前市值","Current Value"), f"${total_value:,.2f}")
        c3.metric(tx("未实现盈亏","Unrealized P&L"), f"${total_unreal:,.2f}")
        c4.metric(tx("已实现盈亏","Realized P&L"), f"${total_real:,.2f}")
        c5.metric(tx("总盈亏","Total P&L"), f"${total_pnl:,.2f}")

    st.caption(tx(
        "transactions.csv 会在网站启动时自动读取，并在每次新增/删除交易后自动更新。Streamlit 免费云端重启后本地文件可能被清除，所以建议保留下载备份。",
        "transactions.csv is loaded on startup and updated after every add/delete. Streamlit Community Cloud local storage may reset after restart, so keep backups."
    ))

with tabs[4]:
    fig = go.Figure()

    for t in TICKERS:
        if t not in data:
            continue
        s = data[t]["Adj Close"].dropna()
        if len(s) < 2:
            continue
        norm = s / s.iloc[0] * 100
        fig.add_trace(go.Scatter(x=norm.index, y=norm, name=t))

    fig.update_layout(
        template="plotly_dark",
        height=520,
        paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220",
        yaxis_title="Start = 100"
    )
    st.plotly_chart(fig, use_container_width=True)

with tabs[5]:
    rows = []
    for t in TICKERS:
        if t not in data:
            continue

        d = data[t]
        div = d["Dividends"]
        div = div[div > 0]

        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=366)
        last12 = div[div.index >= cutoff]
        annual_div = float(last12.sum())

        current_price = float(d["Close"].iloc[-1])
        approx_yield = annual_div / current_price * 100 if current_price > 0 else np.nan

        rows.append({
            "ETF": t,
            "12M Dividend/Share": annual_div,
            "Approx Yield %": approx_yield,
            "Payments": len(last12)
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

st.caption(tx(
    "“可以买 / 先观察 / 先不要买”是技术指标规则信号，不是保证盈利或个性化投资建议。",
    "“Buy / Wait / Do not buy yet” is a technical rule signal, not a guarantee of profit or personalized investment advice."
))
