
import os
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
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
    background:#121c2f;border:1px solid #263a5b;border-radius:14px;padding:10px
}
</style>
""", unsafe_allow_html=True)

LANG = st.sidebar.radio("语言 / Language", ["中文", "English"], horizontal=True)
def tx(cn, en): return cn if LANG == "中文" else en

CSV_PATH = Path("transactions.csv")
DEFAULT_WATCHLIST = ["QQQ", "VOO", "SGOV"]

# ---------- market data ----------
@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(ticker, period="6mo"):
    t = ticker.strip().upper()
    df = yf.download(
        t, period=period, interval="1d",
        progress=False, auto_adjust=False,
        actions=True, threads=False
    )
    if df is None or df.empty:
        raise ValueError(f"No data for {t}")
    if isinstance(df.columns, pd.MultiIndex):
        if t in df.columns.get_level_values(-1):
            df = df.xs(t, axis=1, level=-1)
        else:
            df.columns = [c[0] for c in df.columns]
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    return df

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
    x["RSI14"] = 100 - 100 / (1 + rs)

    x["CROSS"] = 0
    gold = (x["DIFF"] > x["DEA"]) & (x["DIFF"].shift(1) <= x["DEA"].shift(1))
    death = (x["DIFF"] < x["DEA"]) & (x["DIFF"].shift(1) >= x["DEA"].shift(1))
    x.loc[gold, "CROSS"] = 1
    x.loc[death, "CROSS"] = -1
    return x

def make_chart(df, ticker):
    z = add_indicators(df)
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        row_heights=[0.53, 0.14, 0.20, 0.13],
        vertical_spacing=0.045,
        subplot_titles=(
            "K线 + EXPMA 5 / 10 / 20 / 60",
            "成交量 / Volume",
            "MACD (12,26,9) · DIFF / DEA / 柱状图",
            "RSI14 · 70超买 / 30超卖"
        )
    )

    fig.add_trace(go.Candlestick(
        x=z.index, open=z["Open"], high=z["High"], low=z["Low"], close=z["Close"],
        name=ticker, increasing_line_color="#42d3a7", decreasing_line_color="#ff6b7a"
    ), row=1, col=1)

    colors = {5:"#f4c95d", 10:"#66a6ff", 20:"#d76fff", 60:"#c9d1d9"}
    for n in [5,10,20,60]:
        fig.add_trace(go.Scatter(
            x=z.index, y=z[f"EXPMA{n}"], name=f"EXPMA{n}",
            line=dict(width=1.5, color=colors[n])
        ), row=1, col=1)

    vc = np.where(z["Close"] >= z["Open"], "#42d3a7", "#ff6b7a")
    fig.add_trace(go.Bar(x=z.index, y=z["Volume"], name="Volume", marker_color=vc), row=2, col=1)

    hc = np.where(z["MACD_HIST"] >= 0, "#42d3a7", "#ff6b7a")
    fig.add_trace(go.Bar(x=z.index, y=z["MACD_HIST"], name="MACD Hist", marker_color=hc), row=3, col=1)
    fig.add_trace(go.Scatter(x=z.index, y=z["DIFF"], name="DIFF", line=dict(color="#67a7ff")), row=3, col=1)
    fig.add_trace(go.Scatter(x=z.index, y=z["DEA"], name="DEA", line=dict(color="#f4c95d")), row=3, col=1)

    cr = z[z["CROSS"] != 0]
    gold = cr[cr["CROSS"] == 1]
    death = cr[cr["CROSS"] == -1]
    fig.add_trace(go.Scatter(
        x=gold.index, y=gold["DIFF"], mode="markers+text", text=["金叉"]*len(gold),
        textposition="top center", marker=dict(size=10, color="#42d3a7"), name="金叉"
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=death.index, y=death["DIFF"], mode="markers+text", text=["死叉"]*len(death),
        textposition="bottom center", marker=dict(size=10, color="#ff6b7a"), name="死叉"
    ), row=3, col=1)

    fig.add_trace(go.Scatter(
        x=z.index, y=z["RSI14"], name="RSI14", line=dict(color="#b99cff")
    ), row=4, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#777", row=4, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#777", row=4, col=1)

    fig.update_layout(
        height=930, template="plotly_dark",
        paper_bgcolor="#0b1220", plot_bgcolor="#0b1220",
        xaxis_rangeslider_visible=False, legend=dict(orientation="h"),
        margin=dict(l=10, r=10, t=55, b=10)
    )
    for ann in fig.layout.annotations:
        ann.font = dict(size=14, color="#ffffff")
        ann.xanchor = "left"
        ann.x = 0.01
    return fig

# ---------- CSV persistence ----------
COLUMNS = ["Date","Ticker","Side","Price","Shares","Amount","Note"]

def empty_transactions():
    return pd.DataFrame(columns=COLUMNS)

def normalize_transactions(df):
    if df is None or df.empty:
        return empty_transactions()
    out = df.copy()
    for c in COLUMNS:
        if c not in out.columns:
            out[c] = "" if c in ["Date","Ticker","Side","Note"] else 0.0
    out = out[COLUMNS]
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
            return empty_transactions()
    return empty_transactions()

def save_transactions(df):
    normalize_transactions(df).to_csv(CSV_PATH, index=False)

if "transactions" not in st.session_state:
    st.session_state.transactions = load_transactions()

# ---------- FIFO accounting ----------
def calculate_positions(tx_df, latest_prices):
    """
    FIFO lots. SELL realizes P&L against oldest BUY lots.
    """
    positions = []
    realized_rows = []

    if tx_df.empty:
        tickers = sorted(set(latest_prices.keys()))
    else:
        tickers = sorted(set(tx_df["Ticker"]).union(latest_prices.keys()))

    for ticker in tickers:
        rows = tx_df[tx_df["Ticker"] == ticker].copy()
        rows = rows.sort_values(["Date"]).reset_index(drop=True)

        lots = []  # [shares_remaining, price]
        realized = 0.0
        sold_proceeds = 0.0
        sold_cost = 0.0

        for _, r in rows.iterrows():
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
                    sold_proceeds += used * price
                    sold_cost += used * lot_price
                    lot_shares -= used
                    remaining -= used
                    if lot_shares <= 1e-12:
                        lots.pop(0)
                    else:
                        lots[0][0] = lot_shares

        shares_left = sum(x[0] for x in lots)
        cost_left = sum(x[0]*x[1] for x in lots)
        avg_cost = cost_left / shares_left if shares_left > 0 else 0.0
        current_price = float(latest_prices.get(ticker, np.nan))
        current_value = shares_left * current_price if pd.notna(current_price) else np.nan
        unrealized = current_value - cost_left if pd.notna(current_value) else np.nan
        unrealized_pct = unrealized / cost_left * 100 if cost_left > 0 and pd.notna(unrealized) else 0.0
        total_pnl = realized + (unrealized if pd.notna(unrealized) else 0.0)

        positions.append({
            "Ticker": ticker,
            "Shares": shares_left,
            "Average Cost": avg_cost,
            "Open Cost": cost_left,
            "Current Price": current_price,
            "Current Value": current_value,
            "Unrealized P&L": unrealized,
            "Unrealized %": unrealized_pct,
            "Realized P&L": realized,
            "Total P&L": total_pnl,
        })

    return pd.DataFrame(positions)

# ---------- UI ----------
st.title("ETF PRO")
st.caption(tx(
    "多股票交易记录 · 买入/卖出 · 盈亏 · 30/90天K线 · EXPMA/MACD/RSI",
    "Multi-stock ledger · Buy/Sell · P&L · 30/90-day candles · EXPMA/MACD/RSI"
))

tabs = st.tabs([
    tx("行情图表","Chart"),
    tx("新增交易","Add Trade"),
    tx("交易记录","Transactions"),
    tx("持仓盈亏","P&L"),
])

# Build ticker universe from transactions + defaults
tx_df = normalize_transactions(st.session_state.transactions)
known_tickers = sorted(set(DEFAULT_WATCHLIST).union(set(tx_df["Ticker"].dropna().tolist())))

with tabs[0]:
    c1, c2 = st.columns([2,1])
    ticker_input = c1.text_input(
        tx("股票代码","Ticker"),
        value=(known_tickers[0] if known_tickers else "QQQ")
    ).upper().strip()
    range_choice = c2.radio(
        tx("K线范围","Candle range"),
        ["30D","90D"], horizontal=True
    )

    try:
        hist = fetch_history(ticker_input, "6mo")
        days = 30 if range_choice == "30D" else 90
        chart_df = hist.tail(days)
        latest = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2])
        st.metric(ticker_input, f"${latest:,.2f}", f"{(latest/prev-1)*100:+.2f}%")
        st.plotly_chart(make_chart(chart_df, ticker_input), use_container_width=True)
    except Exception as e:
        st.error(tx("找不到这个股票代码，或行情暂时无法读取。","Ticker not found or market data unavailable."))
        st.caption(str(e))

with tabs[1]:
    st.markdown("### " + tx("新增一笔买入或卖出","Add a buy or sell"))

    a,b,c,d = st.columns(4)
    trade_ticker = a.text_input("Ticker", value="QQQ", key="trade_ticker").upper().strip()
    trade_date = b.date_input(tx("日期","Date"), value=date.today(), key="trade_date")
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

    note = st.text_input(tx("备注（可选）","Note (optional)"))

    if st.button(tx("保存这笔交易","Save trade"), use_container_width=True):
        if not trade_ticker or price <= 0 or shares <= 0:
            st.warning(tx("请输入有效的股票代码、价格和金额/股数。","Enter a valid ticker, price and amount/shares."))
        else:
            # Verify ticker exists
            try:
                _ = fetch_history(trade_ticker, "1mo")
            except Exception:
                st.error(tx("这个股票代码无法验证，请检查代码。","Ticker could not be verified."))
                st.stop()

            new_row = pd.DataFrame([{
                "Date": str(trade_date),
                "Ticker": trade_ticker,
                "Side": side,
                "Price": float(price),
                "Shares": float(shares),
                "Amount": float(amount),
                "Note": note,
            }])

            updated = pd.concat([normalize_transactions(st.session_state.transactions), new_row], ignore_index=True)
            st.session_state.transactions = normalize_transactions(updated)
            save_transactions(st.session_state.transactions)
            st.success(tx("已保存到 transactions.csv。","Saved to transactions.csv."))

with tabs[2]:
    st.markdown("### " + tx("交易记录","Transaction history"))
    tx_df = normalize_transactions(st.session_state.transactions)

    uploaded = st.file_uploader(
        tx("上传 CSV 恢复记录","Upload CSV to restore transactions"),
        type=["csv"]
    )
    if uploaded is not None:
        try:
            imported = normalize_transactions(pd.read_csv(uploaded))
            st.session_state.transactions = imported
            save_transactions(imported)
            st.success(tx("CSV 已导入并保存。","CSV imported and saved."))
            tx_df = imported
        except Exception as e:
            st.error(str(e))

    if tx_df.empty:
        st.info(tx("还没有交易记录。","No transactions yet."))
    else:
        st.dataframe(tx_df, use_container_width=True)
        st.download_button(
            tx("下载 CSV 备份","Download CSV backup"),
            tx_df.to_csv(index=False).encode(),
            file_name="transactions.csv",
            mime="text/csv"
        )

        delete_idx = st.selectbox(
            tx("删除一笔记录（可选）","Delete a transaction (optional)"),
            ["—"] + [f"{i}: {r['Date']} {r['Ticker']} {r['Side']} {r['Shares']:.4f}" for i,r in tx_df.iterrows()]
        )
        if delete_idx != "—" and st.button(tx("删除所选记录","Delete selected transaction")):
            idx = int(delete_idx.split(":")[0])
            tx_df = tx_df.drop(index=idx).reset_index(drop=True)
            st.session_state.transactions = tx_df
            save_transactions(tx_df)
            st.rerun()

with tabs[3]:
    tx_df = normalize_transactions(st.session_state.transactions)
    tickers = sorted(set(tx_df["Ticker"])) if not tx_df.empty else []

    latest_prices = {}
    for ticker in tickers:
        try:
            h = fetch_history(ticker, "1mo")
            latest_prices[ticker] = float(h["Close"].iloc[-1])
        except Exception:
            latest_prices[ticker] = np.nan

    positions = calculate_positions(tx_df, latest_prices)

    st.markdown("### " + tx("当前持仓 + 已实现/未实现盈亏","Positions + realized/unrealized P&L"))

    if positions.empty:
        st.info(tx("先添加交易记录。","Add transactions first."))
    else:
        st.dataframe(positions, use_container_width=True)

        total_open_cost = positions["Open Cost"].fillna(0).sum()
        total_value = positions["Current Value"].fillna(0).sum()
        total_unrealized = positions["Unrealized P&L"].fillna(0).sum()
        total_realized = positions["Realized P&L"].fillna(0).sum()
        total_pnl = positions["Total P&L"].fillna(0).sum()

        a,b,c,d,e = st.columns(5)
        a.metric(tx("剩余持仓成本","Open cost"), f"${total_open_cost:,.2f}")
        b.metric(tx("当前市值","Current value"), f"${total_value:,.2f}")
        c.metric(tx("未实现盈亏","Unrealized P&L"), f"${total_unrealized:,.2f}")
        d.metric(tx("已实现盈亏","Realized P&L"), f"${total_realized:,.2f}")
        e.metric(tx("总盈亏","Total P&L"), f"${total_pnl:,.2f}")

st.caption(tx(
    "CSV 会在网站运行期间自动读取和更新；但 Streamlit 免费云端重启后本地文件可能被清除，所以建议定期下载 transactions.csv 备份。",
    "CSV is automatically read and updated while the app runs. Streamlit Community Cloud storage can reset on restart, so download transactions.csv backups regularly."
))
