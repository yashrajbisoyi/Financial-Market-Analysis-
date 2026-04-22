import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from textblob import TextBlob
from wordcloud import WordCloud


st.set_page_config(
    page_title="Financial Market Analysis Dashboard",
    page_icon="FM",
    layout="wide",
)


STOCKS = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN"]
NEWS_HEADLINES = [
    "Market opens higher as banking stocks lead broad-based rally",
    "IT shares slip after cautious management commentary on global demand",
    "Energy companies gain on stronger commodity prices and firm margins",
    "Retail investors stay selective ahead of upcoming policy announcements",
    "Private banks report stable asset quality and healthy credit growth",
    "Pharma stocks rise as export outlook improves across key markets",
    "Auto sector sentiment strengthens on improving monthly sales numbers",
    "Midcap shares see profit booking after a sharp multi-week run-up",
]


@st.cache_data
def load_market_data(days: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    frames = []

    for index, symbol in enumerate(STOCKS):
        base_price = 800 + index * 240
        daily_returns = rng.normal(loc=0.0008, scale=0.017 + index * 0.0015, size=days)
        close = base_price * np.cumprod(1 + daily_returns)
        open_price = close * (1 + rng.normal(0, 0.004, size=days))
        high = np.maximum(open_price, close) * (1 + rng.uniform(0.001, 0.02, size=days))
        low = np.minimum(open_price, close) * (1 - rng.uniform(0.001, 0.02, size=days))
        volume = rng.integers(200_000, 1_400_000, size=days)

        frame = pd.DataFrame(
            {
                "Date": dates,
                "Stock": symbol,
                "Open": open_price,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": volume,
            }
        )
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data["Daily Return"] = data.groupby("Stock")["Close"].pct_change().fillna(0.0)
    data["MA20"] = data.groupby("Stock")["Close"].transform(lambda s: s.rolling(20).mean())
    data["MA50"] = data.groupby("Stock")["Close"].transform(lambda s: s.rolling(50).mean())
    data["Volatility"] = (
        data.groupby("Stock")["Daily Return"].transform(lambda s: s.rolling(20).std() * np.sqrt(252))
    )
    return data


@st.cache_data
def load_news_sentiment() -> pd.DataFrame:
    sentiments = []
    for headline in NEWS_HEADLINES:
        polarity = TextBlob(headline).sentiment.polarity
        if polarity > 0.1:
            label = "Positive"
        elif polarity < -0.1:
            label = "Negative"
        else:
            label = "Neutral"
        sentiments.append({"Headline": headline, "Polarity": polarity, "Sentiment": label})
    return pd.DataFrame(sentiments)


def format_metric(value: float) -> str:
    return f"{value:,.2f}"


def render_overview(data: pd.DataFrame) -> None:
    latest = data.sort_values("Date").groupby("Stock").tail(1).reset_index(drop=True)
    avg_close = latest["Close"].mean()
    avg_daily_return = latest["Daily Return"].mean() * 100
    avg_volatility = latest["Volatility"].fillna(0).mean() * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Tracked Stocks", str(latest["Stock"].nunique()))
    col2.metric("Average Latest Close", format_metric(avg_close))
    col3.metric("Average Daily Return", f"{avg_daily_return:.2f}%")

    st.caption(f"Average rolling annualized volatility: {avg_volatility:.2f}%")

    trend_chart = px.line(
        data,
        x="Date",
        y="Close",
        color="Stock",
        title="Multi-Stock Closing Price Trend",
        template="plotly_white",
    )
    trend_chart.update_layout(legend_title_text="Stock")
    st.plotly_chart(trend_chart, use_container_width=True)


def render_stock_trends(data: pd.DataFrame, selected_stock: str) -> None:
    stock_data = data[data["Stock"] == selected_stock].copy()
    latest_close = stock_data["Close"].iloc[-1]
    price_change = ((latest_close / stock_data["Close"].iloc[0]) - 1) * 100

    col1, col2 = st.columns(2)
    col1.metric("Latest Close", format_metric(latest_close))
    col2.metric("Period Return", f"{price_change:.2f}%")

    fig = px.line(
        stock_data,
        x="Date",
        y=["Close", "MA20", "MA50"],
        title=f"{selected_stock} Trend With Moving Averages",
        template="plotly_white",
    )
    fig.update_layout(yaxis_title="Price")
    st.plotly_chart(fig, use_container_width=True)

    candle = px.bar(
        stock_data.tail(30),
        x="Date",
        y="Volume",
        title=f"{selected_stock} Volume (Last 30 Days)",
        template="plotly_white",
    )
    st.plotly_chart(candle, use_container_width=True)


def render_volatility(data: pd.DataFrame) -> None:
    latest_vol = (
        data.sort_values("Date")
        .groupby("Stock")
        .tail(1)[["Stock", "Volatility"]]
        .fillna(0)
        .sort_values("Volatility", ascending=False)
    )
    latest_vol["VolatilityPct"] = latest_vol["Volatility"] * 100

    fig = px.bar(
        latest_vol,
        x="Stock",
        y="VolatilityPct",
        color="Stock",
        title="Latest 20-Day Annualized Volatility",
        template="plotly_white",
    )
    fig.update_layout(showlegend=False, yaxis_title="Volatility (%)")
    st.plotly_chart(fig, use_container_width=True)

    returns = data.pivot(index="Date", columns="Stock", values="Daily Return").dropna()
    st.dataframe(returns.describe().T.round(4), use_container_width=True)


def render_sentiment() -> None:
    sentiment_df = load_news_sentiment()
    st.dataframe(sentiment_df, use_container_width=True)

    count_fig = px.histogram(
        sentiment_df,
        x="Sentiment",
        color="Sentiment",
        title="News Sentiment Distribution",
        template="plotly_white",
    )
    count_fig.update_layout(showlegend=False)
    st.plotly_chart(count_fig, use_container_width=True)

    wordcloud = WordCloud(width=1200, height=500, background_color="white").generate(
        " ".join(sentiment_df["Headline"])
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)


def render_correlation(data: pd.DataFrame) -> None:
    pivot_df = data.pivot(index="Date", columns="Stock", values="Close")
    correlation_matrix = pivot_df.corr()

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(correlation_matrix, annot=True, cmap="RdYlGn", fmt=".2f", ax=ax)
    ax.set_title("Closing Price Correlation Heatmap")
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(correlation_matrix.round(3), use_container_width=True)


def main() -> None:
    st.title("Financial Market Analysis Dashboard")
    st.write(
        "A local Streamlit dashboard for stock trend analysis, volatility tracking, "
        "sentiment scoring, and correlation exploration."
    )

    data = load_market_data()

    st.sidebar.header("Controls")
    selected_feature = st.sidebar.selectbox(
        "Select Feature",
        ["Overview", "Stock Trends", "Volatility", "Sentiment Analysis", "Correlation Heatmap"],
    )
    selected_stock = st.sidebar.selectbox("Select Stock", STOCKS)
    lookback_days = st.sidebar.slider("Lookback Days", min_value=30, max_value=180, value=120, step=10)

    filtered_data = data[data["Date"] >= data["Date"].max() - pd.Timedelta(days=lookback_days - 1)].copy()

    if selected_feature == "Overview":
        render_overview(filtered_data)
    elif selected_feature == "Stock Trends":
        render_stock_trends(filtered_data, selected_stock)
    elif selected_feature == "Volatility":
        render_volatility(filtered_data)
    elif selected_feature == "Sentiment Analysis":
        render_sentiment()
    elif selected_feature == "Correlation Heatmap":
        render_correlation(filtered_data)


if __name__ == "__main__":
    main()
