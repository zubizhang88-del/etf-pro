
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="ETF PRO", page_icon="📈", layout="wide")

st.markdown("""
<style>
.stApp{background:#0b1220;color:#e8eef8}
.block-container{max-width:1500px;padding-top:1rem}
[data-testid="stSidebar"]{background:#0f1829}
div[data-testid="stMetric"]{background:#121c2f;border:1px solid #263a5b;border-radius:14px;padding:10px}
</style>
""", unsafe_allow_html=True)

TICKERS=["QQQ","VOO","SGOV"]
LANG=st.sidebar.radio("语言 / Language",["中文","English"],horizontal=True)

def tx(cn,en): return cn if LANG=="中文" else en

@st.cache_data(ttl=900, show_spinner=False)
def load(t):
    d=yf.Ticker(t).history(period="5y",interval="1d",auto_adjust=False,actions=True,repair=True)
    if d.empty: raise ValueError(f"No data for {t}")
    if getattr(d.index,"tz",None) is not None: d.index=d.index.tz_localize(None)
    if "Adj Close" not in d: d["Adj Close"]=d["Close"]
    if "Dividends" not in d: d["Dividends"]=0.0
    return d

def resample(d,tf):
    if tf=="D": return d.copy()
    rule="W-FRI" if tf=="W" else "ME"
    return pd.DataFrame({
        "Open":d.Open.resample(rule).first(),
        "High":d.High.resample(rule).max(),
        "Low":d.Low.resample(rule).min(),
        "Close":d.Close.resample(rule).last(),
        "Adj Close":d["Adj Close"].resample(rule).last(),
        "Volume":d.Volume.resample(rule).sum(),
        "Dividends":d.Dividends.resample(rule).sum(),
    }).dropna(subset=["Open","High","Low","Close"])

def ind(d):
    x=d.copy()
    for n in [5,10,20,60]:
        x[f"EXPMA{n}"]=x.Close.ewm(span=n,adjust=False).mean()
    e12=x.Close.ewm(span=12,adjust=False).mean()
    e26=x.Close.ewm(span=26,adjust=False).mean()
    x["DIFF"]=e12-e26
    x["DEA"]=x.DIFF.ewm(span=9,adjust=False).mean()
    x["HIST"]=(x.DIFF-x.DEA)*2
    delta=x.Close.diff()
    gain=delta.clip(lower=0)
    loss=(-delta.clip(upper=0))
    ag=gain.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    al=loss.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rs=ag/al.replace(0,np.nan)
    x["RSI"]=100-(100/(1+rs))
    x["VOL20"]=x.Volume.rolling(20).mean()
    x["CROSS"]=np.where((x.DIFF>x.DEA)&(x.DIFF.shift(1)<=x.DEA.shift(1)),1,
                np.where((x.DIFF<x.DEA)&(x.DIFF.shift(1)>=x.DEA.shift(1)),-1,0))
    return x

def signal(x):
    z=ind(x)
    r=z.iloc[-1]
    score=50
    reasons=[]
    if r.Close>r.EXPMA20>r.EXPMA60:
        score+=20; reasons.append(tx("价格站上EXPMA20和60","Price above EXPMA20 and 60"))
    elif r.Close<r.EXPMA20<r.EXPMA60:
        score-=20; reasons.append(tx("价格低于EXPMA20和60","Price below EXPMA20 and 60"))
    if r.DIFF>r.DEA:
        score+=15; reasons.append("MACD DIFF > DEA")
    else:
        score-=15; reasons.append("MACD DIFF < DEA")
    if pd.notna(r.RSI):
        if 50<=r.RSI<70: score+=10
        elif 30<r.RSI<50: score-=5
        elif r.RSI>=70: score-=5
        elif r.RSI<=30: score+=5
    if pd.notna(r.VOL20) and r.Volume>r.VOL20:
        if z.Close.iloc[-1]>z.Close.iloc[-2]: score+=5
        else: score-=5
    score=int(np.clip(score,0,100))
    if score>=70:
        action=tx("可以买（技术面偏强）","Buy zone (technical strength)")
    elif score>=50:
        action=tx("先观察 / 小仓位","Wait / small position")
    else:
        action=tx("先不要买","Do not buy yet")
    return score,action,reasons,z

def chart(z,t):
    f=make_subplots(rows=4,cols=1,shared_xaxes=True,
        row_heights=[.52,.14,.21,.13],vertical_spacing=.025)
    f.add_trace(go.Candlestick(x=z.index,open=z.Open,high=z.High,low=z.Low,close=z.Close,
        name=t,increasing_line_color="#42d3a7",decreasing_line_color="#ff6b7a"),row=1,col=1)
    cols={5:"#f4c95d",10:"#66a6ff",20:"#d76fff",60:"#9aa7b8"}
    for n in [5,10,20,60]:
        f.add_trace(go.Scatter(x=z.index,y=z[f"EXPMA{n}"],name=f"EXPMA{n}",
                               line=dict(width=1.4,color=cols[n])),row=1,col=1)
    vc=np.where(z.Close>=z.Open,"#42d3a7","#ff6b7a")
    f.add_trace(go.Bar(x=z.index,y=z.Volume,name="Volume",marker_color=vc),row=2,col=1)
    hc=np.where(z.HIST>=0,"#42d3a7","#ff6b7a")
    f.add_trace(go.Bar(x=z.index,y=z.HIST,name="MACD Hist",marker_color=hc),row=3,col=1)
    f.add_trace(go.Scatter(x=z.index,y=z.DIFF,name="DIFF",line=dict(color="#67a7ff")),row=3,col=1)
    f.add_trace(go.Scatter(x=z.index,y=z.DEA,name="DEA",line=dict(color="#f4c95d")),row=3,col=1)
    cr=z[z.CROSS!=0]
    g=cr[cr.CROSS==1]; d=cr[cr.CROSS==-1]
    f.add_trace(go.Scatter(x=g.index,y=g.DIFF,mode="markers+text",text=["金叉"]*len(g),
                           textposition="top center",marker=dict(color="#42d3a7",size=9)),row=3,col=1)
    f.add_trace(go.Scatter(x=d.index,y=d.DIFF,mode="markers+text",text=["死叉"]*len(d),
                           textposition="bottom center",marker=dict(color="#ff6b7a",size=9)),row=3,col=1)
    f.add_trace(go.Scatter(x=z.index,y=z.RSI,name="RSI14",line=dict(color="#b99cff")),row=4,col=1)
    f.add_hline(y=70,line_dash="dot",line_color="#777",row=4,col=1)
    f.add_hline(y=30,line_dash="dot",line_color="#777",row=4,col=1)
    f.update_layout(height=950,template="plotly_dark",paper_bgcolor="#0b1220",plot_bgcolor="#0b1220",
                    xaxis_rangeslider_visible=False,legend=dict(orientation="h"),margin=dict(l=10,r=10,t=35,b=10))
    return f

data={}
for t in TICKERS:
    try: data[t]=load(t)
    except Exception as e: st.error(f"{t}: {e}")

st.title("ETF PRO")
st.caption(tx("QQQ / VOO / SGOV · 日K/周K/月K · EXPMA · MACD · RSI · 持仓盈亏",
              "QQQ / VOO / SGOV · Daily/Weekly/Monthly · EXPMA · MACD · RSI · P&L"))

tabs=st.tabs([tx("总览","Overview"),tx("技术分析","Technical"),tx("买入信号","Buy Signal"),
              tx("我的持仓","Holdings"),tx("对比","Compare"),tx("分红","Dividends")])

with tabs[0]:
    cs=st.columns(3)
    for i,t in enumerate(TICKERS):
        d=data[t]; p=d.Close.iloc[-1]; prev=d.Close.iloc[-2]
        cs[i].metric(t,f"${p:,.2f}",f"{(p/prev-1)*100:+.2f}%")
    st.caption(tx("数据来源：Yahoo Finance，可能延迟。","Data: Yahoo Finance; may be delayed."))

with tabs[1]:
    a,b,c=st.columns(3)
    t=a.selectbox("ETF",TICKERS)
    tf=b.selectbox(tx("K线周期","Timeframe"),[tx("日K","Daily"),tx("周K","Weekly"),tx("月K","Monthly")])
    rng=c.selectbox(tx("时间范围","Range"),["1M","3M","6M","1Y","2Y","5Y"],index=3)
    tfcode={tx("日K","Daily"):"D",tx("周K","Weekly"):"W",tx("月K","Monthly"):"M"}[tf]
    days={"1M":31,"3M":92,"6M":184,"1Y":366,"2Y":732,"5Y":3650}[rng]
    base=data[t][data[t].index>=pd.Timestamp.now().normalize()-pd.Timedelta(days=days)]
    z=ind(resample(base,tfcode))
    st.plotly_chart(chart(z,t),use_container_width=True)

with tabs[2]:
    for t in TICKERS:
        score,action,reasons,z=signal(data[t].tail(260))
        c1,c2,c3=st.columns([1,1,2])
        c1.metric(t,f"{score}/100")
        c2.metric(tx("状态","Status"),action)
        last=z.iloc[-1]
        c3.write(f"RSI14: {last.RSI:.1f} | DIFF: {last.DIFF:.2f} | DEA: {last.DEA:.2f}")
        for r in reasons: st.write("• "+r)
        st.divider()


with tabs[3]:
    st.info(tx(
        "这里改成“交易记录”模式：以后每次加仓都新增一笔，不用改旧数据。网站会自动算总股数、平均成本、当前市值和总盈亏。",
        "This page uses a transaction ledger: add a new purchase each time you buy more. The app recalculates shares, average cost, current value and total P&L automatically."
    ))

    if "transactions" not in st.session_state:
        st.session_state.transactions = []

    st.markdown("### " + tx("新增一笔买入","Add a purchase"))
    c1,c2,c3,c4 = st.columns(4)
    buy_etf = c1.selectbox("ETF", TICKERS, key="buy_etf")
    buy_date = c2.date_input(tx("买入日期","Buy date"), key="buy_date")
    entry_mode = c3.selectbox(tx("录入方式","Entry mode"),
                              [tx("按投入金额","By amount invested"), tx("按股数","By shares")],
                              key="entry_mode")
    buy_price = c4.number_input(tx("买入价格","Buy price"), min_value=0.0, step=0.01, key="buy_price")

    c5,c6 = st.columns(2)
    if entry_mode == tx("按投入金额","By amount invested"):
        amount = c5.number_input(tx("投入金额","Amount invested"), min_value=0.0, step=50.0, key="buy_amount")
        shares = amount / buy_price if buy_price > 0 else 0.0
        c6.metric(tx("自动换算股数","Calculated shares"), f"{shares:.6f}")
    else:
        shares = c5.number_input(tx("股数","Shares"), min_value=0.0, step=0.01, key="buy_shares")
        amount = shares * buy_price
        c6.metric(tx("自动换算投入金额","Calculated amount"), f"${amount:,.2f}")

    if st.button(tx("添加这笔买入","Add purchase"), use_container_width=True):
        if buy_price <= 0 or shares <= 0 or amount <= 0:
            st.warning(tx("请输入有效的买入价格和金额/股数。","Enter a valid buy price and amount/shares."))
        else:
            st.session_state.transactions.append({
                "Date": str(buy_date),
                "ETF": buy_etf,
                "Price": float(buy_price),
                "Shares": float(shares),
                "Amount": float(amount),
            })
            st.success(tx("已添加。以后加仓时再新增一笔即可。","Added. Add another row whenever you buy more."))

    st.markdown("### " + tx("交易记录","Transaction history"))
    tx_df = pd.DataFrame(st.session_state.transactions)
    if tx_df.empty:
        st.caption(tx(
            "目前还没有记录。你可以先把现有买入录进去，例如：SGOV $1000；QQQ $150；VOO $150。",
            "No transactions yet. You can start by entering your current purchases, e.g. SGOV $1000, QQQ $150, VOO $150."
        ))
    else:
        st.dataframe(tx_df, use_container_width=True)

        del_index = st.selectbox(
            tx("删除某一笔（可选）","Delete a transaction (optional)"),
            ["—"] + [f"{i+1}: {r['ETF']} · {r['Date']} · ${r['Amount']:.2f}" for i,r in tx_df.iterrows()]
        )
        if del_index != "—" and st.button(tx("删除所选记录","Delete selected transaction")):
            idx = int(del_index.split(":")[0]) - 1
            st.session_state.transactions.pop(idx)
            st.rerun()

    st.markdown("### " + tx("当前持仓汇总","Current holdings summary"))
    summary_rows = []
    for t in TICKERS:
        trows = tx_df[tx_df["ETF"] == t] if not tx_df.empty else pd.DataFrame()
        if trows.empty:
            total_shares = total_cost = avg_cost = 0.0
        else:
            total_shares = float(trows["Shares"].sum())
            total_cost = float(trows["Amount"].sum())
            avg_cost = total_cost / total_shares if total_shares > 0 else 0.0
        cur_price = float(data[t].Close.iloc[-1])
        cur_value = total_shares * cur_price
        pnl = cur_value - total_cost
        pnl_pct = pnl / total_cost * 100 if total_cost > 0 else 0.0
        summary_rows.append({
            "ETF": t,
            "Shares": total_shares,
            "Average Cost": avg_cost,
            "Total Invested": total_cost,
            "Current Price": cur_price,
            "Current Value": cur_value,
            "P&L": pnl,
            "P&L %": pnl_pct,
        })

    sum_df = pd.DataFrame(summary_rows)
    st.dataframe(sum_df, use_container_width=True)

    total_cost_all = float(sum_df["Total Invested"].sum())
    total_value_all = float(sum_df["Current Value"].sum())
    total_pnl_all = total_value_all - total_cost_all
    total_pct_all = total_pnl_all / total_cost_all * 100 if total_cost_all > 0 else 0.0

    a,b,c = st.columns(3)
    a.metric(tx("总投入","Total invested"), f"${total_cost_all:,.2f}")
    b.metric(tx("当前总市值","Current value"), f"${total_value_all:,.2f}")
    c.metric(tx("总盈亏","Total P&L"), f"${total_pnl_all:,.2f}", f"{total_pct_all:+.2f}%")

    if not tx_df.empty:
        st.download_button(
            tx("下载交易记录CSV","Download transactions CSV"),
            tx_df.to_csv(index=False).encode(),
            "ETF_PRO_transactions.csv",
            "text/csv"
        )

        uploaded_tx = st.file_uploader(tx("导入交易记录CSV","Import transactions CSV"), type=["csv"], key="tx_import")
        if uploaded_tx is not None:
            try:
                imp = pd.read_csv(uploaded_tx)
                required = {"Date","ETF","Price","Shares","Amount"}
                if required.issubset(set(imp.columns)):
                    st.session_state.transactions = imp.to_dict("records")
                    st.success(tx("交易记录已导入。","Transactions imported."))
                else:
                    st.error(tx("CSV格式不对。","CSV format is invalid."))
            except Exception as e:
                st.error(str(e))

with tabs[4]:
    fig=go.Figure()
    for t in TICKERS:
        s=data[t]["Adj Close"].dropna()
        n=s/s.iloc[0]*100
        fig.add_trace(go.Scatter(x=n.index,y=n,name=t))
    fig.update_layout(template="plotly_dark",height=520,paper_bgcolor="#0b1220",plot_bgcolor="#0b1220",yaxis_title="Start=100")
    st.plotly_chart(fig,use_container_width=True)

with tabs[5]:
    out=[]
    for t in TICKERS:
        d=data[t]
        div=d.Dividends[d.Dividends>0]
        last12=div[div.index>=pd.Timestamp.now().normalize()-pd.Timedelta(days=366)]
        annual=float(last12.sum())
        y=annual/float(d.Close.iloc[-1])*100 if d.Close.iloc[-1]>0 else np.nan
        out.append([t,annual,y,len(last12)])
    st.dataframe(pd.DataFrame(out,columns=["ETF","12M Dividend/Share","Approx Yield %","Payments"]),use_container_width=True)

st.caption(tx(
    "“可以买 / 先观察 / 先不要买”是基于技术指标的规则信号，不是保证盈利的投资建议。",
    "“Buy / Wait / Do not buy yet” is a rules-based technical signal, not a guarantee or personalized investment advice."
))
