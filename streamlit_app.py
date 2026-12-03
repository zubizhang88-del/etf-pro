import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timezone

st.set_page_config(page_title='ETF PRO', layout='wide')
st.markdown('''<style>.stApp {background:#141e30;color:#e5edf9} [data-testid="stHeader"]{background:#141e30} [data-testid="stMetric"]{background:#202e44;padding:16px;border-radius:8px} h1,h2,h3,p,label{color:#e5edf9!important}</style>''',unsafe_allow_html=True)
st.title('ETF PRO | ETF 量化分析终端')
st.caption('QQQ / VOO / SGOV · USD · Yahoo Finance · Daily bars / 日线，可能延迟')
TICKERS=['QQQ','VOO','SGOV']
COLORS=['#83aaff','#43d6b0','#f4cc70']
@st.cache_data(ttl=900)
def load(ticker):
    d=yf.Ticker(ticker).history(period='5y',auto_adjust=False,timeout=15)
    if d.empty: raise ValueError('No market data')
    d.index=pd.to_datetime(d.index).tz_localize(None).normalize()
    return d.dropna(subset=['Close']),datetime.now(timezone.utc)

if st.button('Refresh / 立即刷新'):
    st.cache_data.clear()

@st.fragment(run_every='15m')
def dashboard():
    data={}; stamps=[]
    for t in TICKERS:
        try:
            data[t],stamp=load(t); stamps.append(stamp)
        except Exception:
            st.warning(f'{t}: 数据暂不可用 / Data unavailable. Please retry later.')
    if not data: return
    st.caption('Fetched UTC / 获取时间: '+min(stamps).strftime('%Y-%m-%d %H:%M')+' · No simulated data / 无模拟行情')
    for col,t in zip(st.columns(3),TICKERS):
        if t in data:
            d=data[t]; c=d.Close; change=(c.iloc[-1]/c.iloc[-2]-1)*100 if len(c)>1 else 0
            col.metric(t,f'${c.iloc[-1]:.2f}',f'{change:+.2f}%'); col.caption(str(d.index[-1].date()))
    period=st.selectbox('Period / 比较周期',['1M','3M','6M','YTD','1Y','5Y'],index=1)
    def subset(d):
        end=d.index[-1]; start=pd.Timestamp(end.year,1,1) if period=='YTD' else end-pd.DateOffset(months={'1M':1,'3M':3,'6M':6,'1Y':12,'5Y':60}[period]); return d.loc[d.index>=start]
    st.subheader('01 · Total return comparison / 复权收益对比')
    prices=pd.concat({t:d['Adj Close'] for t,d in data.items()},axis=1,join='inner').dropna(); prices=subset(prices) if not prices.empty else prices
    fig=go.Figure(); rows=[]
    if len(prices)>1:
        for t in prices:
            p=prices[t]; r=p.pct_change().dropna(); vol=r.std()*np.sqrt(252); dd=(p/p.cummax()-1).min(); sharpe=r.mean()*252/vol if vol>0 else np.nan
            fig.add_scatter(x=p.index,y=p/p.iloc[0]*100,name=t,line=dict(color=COLORS[TICKERS.index(t)]))
            rows.append({'ETF':t,'Return / 收益 %':round((p.iloc[-1]/p.iloc[0]-1)*100,2),'Drawdown / 回撤 %':round(dd*100,2),'Volatility / 波动 %':round(vol*100,2),'Sharpe (rf=0)':round(sharpe,2)})
        fig.update_layout(template='plotly_dark',paper_bgcolor='#141e30',plot_bgcolor='#141e30',height=380,legend=dict(orientation='h')); st.plotly_chart(fig,use_container_width=True); st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    else: st.info('Not enough common history / 共同历史数据不足')
    st.subheader('02 · Technical analysis / 技术分析')
    t=st.selectbox('ETF',list(data)); d=data[t].copy(); c=d.Close
    for n in [10,20,50]: d[f'MA{n}']=c.rolling(n).mean()
    d['MACD']=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); d['Signal']=d.MACD.ewm(span=9,adjust=False).mean(); d['Hist']=d.MACD-d.Signal
    delta=c.diff(); gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); d['RSI']=100-100/(1+gain/loss.replace(0,np.nan)); d.loc[(loss==0)&(gain>0),'RSI']=100; d.loc[(loss==0)&(gain==0),'RSI']=50
    z=subset(d); f=make_subplots(rows=4,cols=1,shared_xaxes=True,vertical_spacing=.035,row_heights=[.49,.17,.19,.15],subplot_titles=['Price / K线','Volume / 成交量','MACD (12,26,9)','RSI14'])
    f.add_trace(go.Candlestick(x=z.index,open=z.Open,high=z.High,low=z.Low,close=z.Close,name=t,increasing_line_color='#43d6b0',decreasing_line_color='#ff7188'),row=1,col=1)
    for n,color in zip([10,20,50],['#f4cc70','#83aaff','#c4a0ff']): f.add_scatter(x=z.index,y=z[f'MA{n}'],name=f'MA{n}',line=dict(color=color,width=1.3),row=1,col=1)
    f.add_bar(x=z.index,y=z.Volume,marker_color=np.where(z.Close>=z.Open,'#43d6b0','#ff7188'),name='Volume',row=2,col=1)
    f.add_bar(x=z.index,y=z.Hist,marker_color=np.where(z.Hist>=0,'#43d6b0','#ff7188'),name='Histogram',row=3,col=1)
    for k,color in [('MACD','#83aaff'),('Signal','#f4cc70')]: f.add_scatter(x=z.index,y=z[k],name=k,line=dict(color=color),row=3,col=1)
    f.add_scatter(x=z.index,y=z.RSI,name='RSI',line=dict(color='#c4a0ff'),row=4,col=1)
    for level in [30,70]: f.add_hline(y=level,line_dash='dot',row=4,col=1)
    f.update_yaxes(range=[0,100],row=4,col=1); f.update_layout(template='plotly_dark',paper_bgcolor='#141e30',plot_bgcolor='#141e30',height=850,xaxis_rangeslider_visible=False,legend=dict(orientation='h')); st.plotly_chart(f,use_container_width=True)
    last=d.iloc[-1]; st.subheader('03 · Daily analysis / 每日技术分析')
    a,b,c=st.columns(3); a.metric('RSI14',f'{last.RSI:.2f}'); b.metric('MACD',f'{last.MACD:.3f}'); c.metric('MA50',f'{last.MA50:.2f}')
    st.write('价格高于50日均线 / Above MA50' if last.Close>last.MA50 else '价格不高于50日均线 / At or below MA50'); st.write('MACD 高于信号线 / Above signal' if last.MACD>last.Signal else 'MACD 不高于信号线 / At or below signal'); st.write('RSI: '+('超买区 / Overbought' if last.RSI>70 else '超卖区 / Oversold' if last.RSI<30 else '中间区 / Neutral'))
    st.caption('规则分析，不是 AI 预测或买卖建议。SGOV 除息可能影响未复权K线。Sharpe 假设无风险利率为零。行情服务可能限流。')
    st.markdown(f'[Market news / 市场新闻](https://finance.yahoo.com/quote/{t}/news/)')
dashboard()
