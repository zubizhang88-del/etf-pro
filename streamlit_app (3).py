
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="ETF PRO", page_icon="📈", layout="wide")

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
LANG = st.sidebar.radio("语言 / Language", ["中文", "English"], horizontal=True)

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

    score = int(np.clip(score, 0, 100))

    if score >= 70:
        action = tx("可以买（技术面偏强）", "Buy zone (technical strength)")
    elif score >= 50:
        action = tx("先观察 / 小仓位", "Wait / small position")
    else:
        action = tx("先不要买", "Do not buy yet")

    return score, action, reasons, z

def technical_chart(z, ticker):
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        row_heights=[0.52, 0.14, 0.21, 0.13],
        vertical_spacing=0.025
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

    # Clear section labels so each indicator area is obvious.
    fig.add_annotation(
        x=0.01, y=0.995, xref="paper", yref="paper",
        text="<b>K线 + EXPMA 5 / 10 / 20 / 60</b>",
        showarrow=False, xanchor="left",
        font=dict(size=15, color="#e8eef8"),
        bgcolor="rgba(18,28,47,0.78)", bordercolor="#263a5b", borderwidth=1
    )
    fig.add_annotation(
        x=0.01, y=0.405, xref="paper", yref="paper",
        text="<b>成交量 / Volume</b>",
        showarrow=False, xanchor="left",
        font=dict(size=13, color="#e8eef8")
    )
    fig.add_annotation(
        x=0.01, y=0.245, xref="paper", yref="paper",
        text="<b>MACD (12,26,9) · DIFF / DEA / 柱状图</b>",
        showarrow=False, xanchor="left",
        font=dict(size=13, color="#e8eef8")
    )
    fig.add_annotation(
        x=0.01, y=0.075, xref="paper", yref="paper",
        text="<b>RSI14 · 70超买 / 30超卖</b>",
        showarrow=False, xanchor="left",
        font=dict(size=13, color="#e8eef8")
    )
    return fig

def period_filter(df, label):
    days = {"1M":31, "3M":92, "6M":184, "1Y":366, "2Y":732, "5Y":3650}[label]
    cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=days)
    return df[df.index >= cutoff].copy()

# Load market data safely.
data = {}
for t in TICKERS:
    try:
        data[t] = load_daily(t)
    except Exception as e:
        st.error(f"{t}: {e}")

if not data:
    st.stop()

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
    a, b, c = st.columns(3)
    ticker = a.selectbox("ETF", [t for t in TICKERS if t in data])

    tf_label = b.selectbox(
        tx("K线周期", "Timeframe"),
        [tx("日K", "Daily"), tx("周K", "Weekly"), tx("月K", "Monthly")]
    )
    tf_map = {
        tx("日K", "Daily"): "D",
        tx("周K", "Weekly"): "W",
        tx("月K", "Monthly"): "M"
    }

    range_label = c.selectbox(tx("时间范围", "Range"), ["1M","3M","6M","1Y","2Y","5Y"], index=3)

    base = period_filter(data[ticker], range_label)
    z = add_indicators(resample_ohlc(base, tf_map[tf_label]))

    st.markdown(
        tx(
            "**图表结构：** 上面 = K线 + EXPMA；中间 = 成交量；再下面 = MACD；最下面 = RSI。",
            "**Chart layout:** Top = Candles + EXPMA; middle = Volume; below = MACD; bottom = RSI."
        )
    )
    st.plotly_chart(technical_chart(z, ticker), use_container_width=True)

with tabs[2]:
    for t in TICKERS:
        if t not in data:
            continue

        score, action, reasons, z = signal_summary(data[t].tail(260))
        row1, row2, row3 = st.columns([1, 1.2, 2])

        row1.metric(t, f"{score}/100")
        row2.metric(tx("状态", "Status"), action)

        last = z.iloc[-1]
        rsi_text = f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "N/A"
        row3.write(
            f"RSI14: {rsi_text} | DIFF: {last['DIFF']:.2f} | DEA: {last['DEA']:.2f}"
        )

        for reason in reasons:
            st.write("• " + reason)
        st.divider()

with tabs[3]:
    st.info(tx(
        "这里用“交易记录”方式。以后每次加仓都新增一笔，不需要修改以前的记录。",
        "Use a transaction ledger. Add a new purchase whenever you buy more; do not edit old purchases."
    ))

    if "transactions" not in st.session_state:
        st.session_state.transactions = []

    st.markdown("### " + tx("新增一笔买入", "Add a purchase"))

    c1, c2, c3, c4 = st.columns(4)
    buy_etf = c1.selectbox("ETF", TICKERS, key="buy_etf")
    buy_date = c2.date_input(tx("买入日期", "Buy date"), key="buy_date")
    entry_mode = c3.selectbox(
        tx("录入方式", "Entry mode"),
        [tx("按投入金额", "By amount invested"), tx("按股数", "By shares")],
        key="entry_mode"
    )
    buy_price = c4.number_input(
        tx("买入价格", "Buy price"),
        min_value=0.0, step=0.01, key="buy_price"
    )

    c5, c6 = st.columns(2)

    if entry_mode == tx("按投入金额", "By amount invested"):
        amount = c5.number_input(
            tx("投入金额", "Amount invested"),
            min_value=0.0, step=50.0, key="buy_amount"
        )
        shares = amount / buy_price if buy_price > 0 else 0.0
        c6.metric(tx("自动换算股数", "Calculated shares"), f"{shares:.6f}")
    else:
        shares = c5.number_input(
            tx("股数", "Shares"),
            min_value=0.0, step=0.01, key="buy_shares"
        )
        amount = shares * buy_price
        c6.metric(tx("自动换算投入金额", "Calculated amount"), f"${amount:,.2f}")

    if st.button(tx("添加这笔买入", "Add purchase"), use_container_width=True):
        if buy_price <= 0 or shares <= 0 or amount <= 0:
            st.warning(tx("请输入有效的买入价格和金额/股数。", "Enter valid price and amount/shares."))
        else:
            st.session_state.transactions.append({
                "Date": str(buy_date),
                "ETF": buy_etf,
                "Price": float(buy_price),
                "Shares": float(shares),
                "Amount": float(amount),
            })
            st.success(tx("已添加。", "Purchase added."))

    tx_df = pd.DataFrame(st.session_state.transactions)

    st.markdown("### " + tx("交易记录", "Transaction history"))
    if tx_df.empty:
        st.caption(tx(
            "你可以先录入现有交易，例如 SGOV $1000、QQQ $150、VOO $150。",
            "Start by entering current purchases, e.g. SGOV $1000, QQQ $150, VOO $150."
        ))
    else:
        st.dataframe(tx_df, use_container_width=True)

    st.markdown("### " + tx("当前持仓汇总", "Current holdings summary"))

    summary = []
    for t in TICKERS:
        current_price = float(data[t]["Close"].iloc[-1])

        if tx_df.empty:
            trows = pd.DataFrame()
        else:
            trows = tx_df[tx_df["ETF"] == t]

        if trows.empty:
            total_shares = 0.0
            total_cost = 0.0
            avg_cost = 0.0
        else:
            total_shares = float(trows["Shares"].sum())
            total_cost = float(trows["Amount"].sum())
            avg_cost = total_cost / total_shares if total_shares > 0 else 0.0

        current_value = total_shares * current_price
        pnl = current_value - total_cost
        pnl_pct = pnl / total_cost * 100 if total_cost > 0 else 0.0

        summary.append({
            "ETF": t,
            "Shares": total_shares,
            "Average Cost": avg_cost,
            "Total Invested": total_cost,
            "Current Price": current_price,
            "Current Value": current_value,
            "P&L": pnl,
            "P&L %": pnl_pct
        })

    sum_df = pd.DataFrame(summary)
    st.dataframe(sum_df, use_container_width=True)

    total_invested = float(sum_df["Total Invested"].sum())
    total_value = float(sum_df["Current Value"].sum())
    total_pnl = total_value - total_invested
    total_pct = total_pnl / total_invested * 100 if total_invested > 0 else 0.0

    a, b, c = st.columns(3)
    a.metric(tx("总投入", "Total invested"), f"${total_invested:,.2f}")
    b.metric(tx("当前总市值", "Current value"), f"${total_value:,.2f}")
    c.metric(tx("总盈亏", "Total P&L"), f"${total_pnl:,.2f}", f"{total_pct:+.2f}%")

    if not tx_df.empty:
        st.download_button(
            tx("下载交易记录CSV", "Download transactions CSV"),
            tx_df.to_csv(index=False).encode(),
            "ETF_PRO_transactions.csv",
            "text/csv"
        )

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
