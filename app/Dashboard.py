"""Streamlit Main Application - Multi-Agent Stock Analysis System (English)"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import time
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

try:
    from src.lstm.lstm_metrics import compute_lstm_model_metrics
    LSTM_METRICS_AVAILABLE = True
    LSTM_METRICS_IMPORT_ERROR = None
except Exception as e:
    compute_lstm_model_metrics = None
    LSTM_METRICS_AVAILABLE = False
    LSTM_METRICS_IMPORT_ERROR = str(e)

# Set page configuration
st.set_page_config(
    page_title="Multi-Agent Stock Quantitative Analysis System",
    layout="wide",
    page_icon="📈"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .signal-buy { color: #00cc00; font-weight: bold; }
    .signal-sell { color: #ff0000; font-weight: bold; }
    .signal-hold { color: #ff9900; font-weight: bold; }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    /* Hide Streamlit deploy button */
    .stAppDeployButton { display: none !important; }
    header [data-testid="stToolbar"] { display: none !important; }
</style>
""", unsafe_allow_html=True)


# Supported 10 stocks
SUPPORTED_STOCKS = [
    "AAPL", "MSFT", "TSLA", "NVDA", "GOOGL",
    "JPM", "AMZN", "XOM", "META", "NFLX"
]


@st.cache_data(show_spinner=False)
def load_lstm_metrics(ticker: str) -> dict:
    """Cache LSTM model training/validation metrics."""
    if not LSTM_METRICS_AVAILABLE:
        return {'error': LSTM_METRICS_IMPORT_ERROR or 'LSTM metrics module unavailable'}
    return compute_lstm_model_metrics(ticker)


def plot_price_chart(price_data: pd.DataFrame, ticker: str = "Stock"):
    """
    Plot price trend candlestick chart

    Args:
        price_data: Price data with OHLCV columns
        ticker: Stock ticker

    Returns:
        plotly Figure object
    """
    if price_data.empty:
        return None

    # Ensure correct data format
    required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    if not all(col in price_data.columns for col in required_columns):
        return None

    # Take only recent 60 days data
    df = price_data.tail(60).copy()

    # Create candlestick chart
    fig = go.Figure(data=[go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price'
    )])

    fig.update_layout(
        title=f'{ticker} Price Trend (Recent 60 Days)',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        template='plotly_white',
        height=400,
        hovermode='x unified'
    )

    return fig


def plot_sentiment_pie_chart(sentiment_details: dict):
    """
    Plot sentiment distribution pie chart

    Args:
        sentiment_details: Sentiment statistics dictionary

    Returns:
        plotly Figure object or None
    """
    if not sentiment_details:
        return None

    try:
        labels = []
        values = []
        colors = []

        if sentiment_details.get('positive_count', 0) > 0:
            labels.append('Positive')
            values.append(sentiment_details['positive_count'])
            colors.append('#00cc00')

        if sentiment_details.get('negative_count', 0) > 0:
            labels.append('Negative')
            values.append(sentiment_details['negative_count'])
            colors.append('#ff0000')

        if sentiment_details.get('neutral_count', 0) > 0:
            labels.append('Neutral')
            values.append(sentiment_details['neutral_count'])
            colors.append('#gray')

        if not values:
            return None

        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            marker=dict(colors=colors),
            textinfo='label+percent',
            textposition='inside'
        )])

        fig.update_layout(
            title='Sentiment Distribution',
            template='plotly_white',
            height=300,
            margin=dict(l=0, r=0, b=0, t=30)
        )

        return fig

    except Exception as e:
        st.error(f"Error creating sentiment chart: {e}")
        return None


def format_technical_indicator(indicators: dict, indicator_name: str):
    """
    Format technical indicator for display

    Args:
        indicators: Technical indicators dictionary
        indicator_name: Name of the indicator

    Returns:
        Dictionary with value and status
    """
    if 'RSI' in indicator_name:
        value = indicators.get('RSI', 50)
        if value < 30:
            status = 'Oversold'
            color = '🟢'
        elif value > 70:
            status = 'Overbought'
            color = '🔴'
        else:
            status = 'Neutral'
            color = '⚪'
        return {'value': f"{value:.2f}", 'status': f"{color} {status}"}

    elif 'MACD' in indicator_name:
        value = indicators.get('MACD', 0)
        signal = indicators.get('MACD_signal', 0)
        if value > signal:
            status = 'Golden Cross'
            color = '🟢'
        else:
            status = 'Death Cross'
            color = '🔴'
        return {'value': f"{value:.4f}", 'status': f"{color} {status}"}

    elif 'BB' in indicator_name:
        value = indicators.get(indicator_name, 0)
        return {'value': f"{value:.2f}", 'status': 'Bollinger Bands'}

    # Default case
    value = indicators.get(indicator_name, 0)
    return {'value': str(value), 'status': 'Unknown'}


def display_fundamental_card(fundamental: dict):
    """
    Display fundamental data card

    Args:
        fundamental: Fundamental data dictionary
    """
    if not fundamental:
        st.info("⚙️ Loading fundamental data...")
        return

    st.header("⚙️ Fundamental Data")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        pe = fundamental.get('PE', 0)
        if pe > 0:
            pe_status = "High" if pe > 40 else "Reasonable" if pe > 15 else "Low"
            st.metric("PE Ratio", f"{pe:.1f}", pe_status)
        else:
            st.metric("PE Ratio", "N/A")

    with col2:
        roe = fundamental.get('ROE', 0)
        if roe > 0:
            st.metric("ROE", f"{roe:.1%}")
        else:
            st.metric("ROE", "N/A")

    with col3:
        beta = fundamental.get('Beta', 0)
        if beta > 0:
            st.metric("Beta", f"{beta:.2f}")
        else:
            st.metric("Beta", "N/A")

    with col4:
        market_cap = fundamental.get('market_cap', 0)
        if market_cap > 0:
            if market_cap > 1e12:
                cap_text = f"{market_cap/1e12:.1f}T"
            elif market_cap > 1e9:
                cap_text = f"{market_cap/1e9:.1f}B"
            elif market_cap > 1e6:
                cap_text = f"{market_cap/1e6:.1f}M"
            else:
                cap_text = f"{market_cap/1e3:.1f}K"
            st.metric("Market Cap", cap_text)
        else:
            st.metric("Market Cap", "N/A")


@st.cache_data(show_spinner=False)
def load_lstm_metrics(ticker: str) -> dict:
    """Cache LSTM model training/validation metrics."""
    if not LSTM_METRICS_AVAILABLE:
        return {'error': LSTM_METRICS_IMPORT_ERROR or 'LSTM metrics module unavailable'}
    return compute_lstm_model_metrics(ticker)


def get_trend_description(trend: str, positive_ratio: float, negative_ratio: float) -> str:
    """Generate trend description"""
    if trend == 'improving':
        return f"Sentiment has improved recently, with positive sentiment rising to {positive_ratio*100:.1f}%. Market outlook for this stock is turning positive."
    elif trend == 'deteriorating':
        return f"Sentiment has deteriorated recently, with negative sentiment rising to {negative_ratio*100:.1f}%. Market concerns are increasing."
    else:
        return f"Sentiment remains stable with balanced bullish and bearish forces. Positive ratio: {positive_ratio*100:.1f}%, Negative ratio: {negative_ratio*100:.1f}%."


def initialize_session_state():
    """Initialize Streamlit session_state variables"""
    if 'analysis_result' not in st.session_state:
        st.session_state.analysis_result = None
    if 'last_analyzed_ticker' not in st.session_state:
        st.session_state.last_analyzed_ticker = None
    if 'analysis_exec_time' not in st.session_state:
        st.session_state.analysis_exec_time = None


def display_analysis_result(result, ticker, exec_time):
    """
    Display analysis results

    Args:
        result: Analysis result dictionary
        ticker: Stock ticker
        exec_time: Execution time
    """
    # Log completion message to console only (not displayed in frontend)
    print(f"✅ Analysis completed! (Time: {exec_time:.2f} seconds)")

    # Check for errors
    if result.get('error'):
        st.error(f"⚠️ Warning during analysis: {result['error']}")

    # ============== Strategy ==============
    if 'strategy' in result and result['strategy']:
        strategy = result['strategy']

    # ============== Price Chart ==============
    if 'price_data' in result and not result['price_data'].empty:

        # Plot price chart
        price_fig = plot_price_chart(result['price_data'], ticker)
        if price_fig:
            st.plotly_chart(price_fig, width='stretch')
        else:
            st.info("⚙️ Loading price data...")

    # ============== Fundamental Data ==============
    if 'fundamental' in result and result['fundamental']:
        display_fundamental_card(result['fundamental'])

    # ============== Technical Analysis ==============
    if 'technical_result' in result and result['technical_result']:
        st.header("🔬 Technical Analysis")
        tech = result['technical_result']

        col1, col2, col3 = st.columns(3)
        with col1:
            signal = tech.get('signal', 'HOLD')
            signal_class = f"signal-{signal.lower()}"
            st.markdown(f'<p class="{signal_class}">Signal: {signal}</p>', unsafe_allow_html=True)

        with col2:
            confidence = tech.get('confidence', 0)
            st.metric("Confidence", f"{confidence*100:.0f}%")

        with col3:
            method = tech.get('analysis_method', 'N/A')
            st.metric("Analysis Method", method)

        # LSTM prediction
        if tech.get('lstm_prediction') is not None:
            lstm_pred = tech['lstm_prediction'] * 100  # Convert to percentage
            delta_color = "normal" if lstm_pred > 0 else "inverse"
            st.metric("LSTM Prediction", f"{lstm_pred:.2f}%", delta=f"{lstm_pred:.2f}%", delta_color=delta_color)

            # LSTM model training and validation metrics
            lstm_metrics = load_lstm_metrics(ticker)
            if lstm_metrics and not lstm_metrics.get('error'):
                train_metrics = lstm_metrics.get('train', {})
                validation_metrics = lstm_metrics.get('validation', {})

            else:
                st.caption("⚠️ Unable to load local LSTM training/validation metrics. Model or data files may be missing.")

        # Reasons
        if tech.get('reasons'):
            st.subheader("Analysis Reasons")
            for reason in tech['reasons']:
                st.markdown(f"- {reason}")

    # ============== Sentiment Analysis ==============
    if 'sentiment_result' in result and result['sentiment_result']:
        st.header("💭 Sentiment Analysis")
        sent = result['sentiment_result']
        signal = sent.get('signal', 'NEUTRAL')
        
        # News statistics and sentiment distribution chart
        details = sent.get('details', {})
        

        # a) Sentiment trend analysis
        # st.markdown("#### Sentiment Trend Analysis")
        trend = details.get('trend', 'stable')
        trend_emoji = {
            'improving': '📈',
            'stable': '➡️',
            'deteriorating': '📉'
        }.get(trend, '➡️')

        trend_text = {
            'improving': 'Sentiment trend improving, recent positive sentiment strengthening',
            'stable': 'Sentiment trend stable, balanced bullish and bearish sentiment',
            'deteriorating': 'Sentiment trend deteriorating, recent negative sentiment increasing'
        }.get(trend, 'Sentiment trend stable')

        col1, col2, col3 = st.columns(3)
        with col1:
            # st.metric("Trend Direction", f"{trend_emoji} {trend.title()}")
            signal= f"{signal}"
            st.metric("Sentiment Signal", signal)
            # st.markdown(f"#### Trend Direction: {trend_emoji} {trend.title()}")  # 5级标题
            # st.markdown(f"{trend_emoji} {trend.title()}")
        with col2:
            score = sent.get('sentiment_score', 0)
            st.metric("Sentiment Score", f"{score:.4f}")
            # st.metric("Trend Description", trend_text)
        with col3:
            confidence = sent.get('confidence', 0)
            st.metric("Confidence", f"{confidence*100:.0f}%")

        # Score
        st.caption("💡 **How Signal Works**: Scores >0.15 = BUY, Scores <-0.15 = SELL, Otherwise = NEUTRAL. Higher absolute score = stronger sentiment conviction.")

        # b) Extreme sentiment news
        st.markdown("#### Extreme Sentiment News")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**🟢 Most Positive News**")
            most_positive = details.get('most_positive')
            if most_positive and most_positive.get('text'):
                st.markdown(f"**Score**: {most_positive.get('score', 0):.3f}")
                st.markdown(f"**Headline**: {most_positive.get('text', '')[:200]}")
            else:
                st.info("No most positive news available")

        with col2:
            st.markdown("**🔴 Most Negative News**")
            most_negative = details.get('most_negative')
            if most_negative and most_negative.get('text'):
                st.markdown(f"**Score**: {most_negative.get('score', 0):.3f}")
                st.markdown(f"**Headline**: {most_negative.get('text', '')[:200]}")
            else:
                st.info("No most negative news available")

        # c) Detailed interpretation
        st.markdown("#### 📝 Detailed Interpretation")

        positive_ratio = details.get('positive_count', 0) / max(details.get('total_count', 1), 1)
        negative_ratio = details.get('negative_count', 0) / max(details.get('total_count', 1), 1)

        interpretation = f"""
        **Sentiment Composition Analysis**:
        - Positive news ratio: {positive_ratio*100:.1f}%
        - Negative news ratio: {negative_ratio*100:.1f}%
        - Neutral news ratio: {(1-positive_ratio-negative_ratio)*100:.1f}%

        **Trend Assessment**: {trend_text}

        **Recent Sentiment Changes**:
        {get_trend_description(trend, positive_ratio, negative_ratio)}
        """

        st.markdown(interpretation)

        st.caption("Sentiment analysis is based on the pre-trained FinBERT model. The system has not additionally trained a specialized sentiment classification model.")


    # ============== Investment Recommendation ==============
    if 'report' in result and result['report']:
        st.header("💡 AI Investment Recommendation")
        report = result['report']

        # Action recommendation
        action = report.get('action', 'HOLD')
        action_emoji = {
            'STRONG_BUY': '🟢🟢',
            'BUY': '🟢',
            'HOLD': '🟡',
            'SELL': '🔴',
            'STRONG_SELL': '🔴🔴'
        }.get(action, '⚪')

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Action", f"{action_emoji} {action}")
        with col2:
            position = report.get('position', '0')
            st.metric("Suggested Position", f"{position}%")
        with col3:
            st.metric("Ticker", report.get('ticker', ticker))

        # Investment reasoning
        st.subheader("📝 Investment Rationale")
        st.info(report.get('reasoning', 'No rationale available'))

 
        # Risk warning
        # st.subheader("⚠️ Risk Warning")
        st.warning(report.get('risk_warning', 'Investment involves risk, please decide cautiously'))

        # Summary by aspect
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Technical Summary**")
            st.text(report.get('technical_summary', 'N/A'))
        with col2:
            st.markdown("**Sentiment Summary**")
            st.text(report.get('sentiment_summary', 'N/A'))
        with col3:
            st.markdown("**Fundamental Summary**")
            st.text(report.get('fundamental_summary', 'N/A'))

       
    # ============== Detailed Data ==============
    # with st.expander("📋 View Complete Analysis Data"):
    #     st.json(result)

    # Disclaimer
    # st.markdown("---")
    st.subheader("⚠️ Risk Warning")
    st.warning("""
    **Disclaimer**: This system is for learning and research purposes only and does not constitute any investment advice.

    Stock investment involves risk, please be cautious when entering the market. The system assumes no responsibility for any losses caused by investment decisions made using this system.
    """)

    # ============== Performance Monitoring ==============
    st.markdown("---")
    st.subheader("⚡ Execution Performance Monitoring")

    perf_col1, perf_col2, perf_col3 = st.columns(3)
    with perf_col1:
        st.metric("Total Execution Time", f"{exec_time:.2f}s")
    with perf_col2:
        st.metric("Last Update", time.strftime("%H:%M:%S"))
    with perf_col3:
        if exec_time > 0:
            st.metric("Performance Status", "Normal" if exec_time < 30 else "Slow")

    # Display timing breakdown for each component (if detailed performance data available)
    if 'performance' in result:
        with st.expander("📊 Detailed Performance Data"):
            perf_data = result['performance']
            st.json(perf_data)


def main():
    """Main function"""
    # Initialize session_state
    initialize_session_state()

    # Page title
    st.markdown('<h1 class="main-header">📈 Multi-Agent Stock Quantitative Analysis System</h1>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Analysis Parameters")

        # Stock selection
        ticker = st.selectbox("Select Stock Ticker", SUPPORTED_STOCKS)

        # Analysis options
        st.subheader("Analysis Options")
        enable_technical = st.checkbox("Technical Analysis", value=True, disabled=True)
        enable_sentiment = st.checkbox("Sentiment Analysis", value=True, disabled=True)

        st.info("This system uses LangGraph multi-agent architecture to automatically execute technical and sentiment analysis")

        # Analysis button
        analyze_btn = st.button("🚀 Start Analysis", type="primary", width='stretch')

    # Main interface
    # Check if there are saved analysis results
    has_saved_result = st.session_state.analysis_result is not None
    current_ticker = st.session_state.last_analyzed_ticker

    if analyze_btn:
        # Show loading status
        start_time = time.time()

        with st.spinner("🤖 AI agent team is analyzing..."):
            try:
                # Import workflow
                from src.agents.langgraph_workflow import StockAnalysisWorkflow

                # Create workflow
                workflow = StockAnalysisWorkflow()

                # Execute analysis
                result = workflow.run(ticker)

                # Calculate execution time
                exec_time = time.time() - start_time

                # Save results to session_state
                st.session_state.analysis_result = result
                st.session_state.last_analyzed_ticker = ticker
                st.session_state.analysis_exec_time = exec_time

                # Display analysis results
                display_analysis_result(result, ticker, exec_time)

            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.exception(e)

    # Check if there are saved analysis results to display
    elif has_saved_result and current_ticker:
        # Display saved analysis results
        saved_result = st.session_state.analysis_result
        saved_exec_time = st.session_state.analysis_exec_time

        # Log to console only
        print(f"📊 Displaying historical analysis results for {current_ticker}")

        display_analysis_result(saved_result, current_ticker, saved_exec_time or 0)

    else:
        # Welcome page
        st.markdown("""
        ## 👋 Welcome to the Multi-Agent Stock Quantitative Analysis System!

        This system is based on **LangGraph** multi-agent architecture, integrating LSTM deep learning, FinBERT sentiment analysis, and LLM reasoning to provide professional stock analysis.

        ### 🤖 System Architecture

        ```
        User inputs stock ticker
            ↓
        【Data Agent】→ Load price, fundamental, news data
            ↓
        【Coordinator Agent】→ LLM decision scheduling strategy
            ↓
        【Parallel/Serial Analysis】
            ├─→ 【Technical Agent】→ LSTM prediction + technical indicators + LLM interpretation
            └─→ 【Sentiment Agent】→ FinBERT sentiment analysis
            ↓
        【Fusion Agent】→ LLM multi-dimensional signal fusion
            ↓
        【Report Agent】→ Generate structured investment report
        ```

        ### 🔬 Technical Analysis
        - **LSTM Deep Learning Model** to predict 5-day price changes
        - Calculate **RSI, MACD, Bollinger Bands** and other technical indicators
        - **LLM intelligent interpretation** of technical signals

        ### 💭 Sentiment Analysis
        - Use **FinBERT model** to analyze news sentiment
        - Aggregate multi-source sentiment data
        - Generate sentiment index (bullish/bearish/neutral)

        ### 🤖 Intelligent Decision
        - **6 AI Agents** working together
        - **LLM fusion** of technical + sentiment + fundamental
        - Generate **structured investment recommendation report**

        ### 🚀 Usage Steps
        1. Select stock ticker on the left sidebar (10 US stocks)
        2. Click "Start Analysis" button
        3. View AI-generated investment recommendation report

        ---

        ### Supported Stocks
        """)

        # Display supported stocks
        col1, col2 = st.columns(2)
        with col1:
            for stock in SUPPORTED_STOCKS[:5]:
                st.markdown(f"- **{stock}**")
        with col2:
            for stock in SUPPORTED_STOCKS[5:]:
                st.markdown(f"- **{stock}**")

        # System features
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
                <div class="metric-card">
                    <h3>🤖</h3>
                    <p>LangGraph Multi-Agent</p>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
                <div class="metric-card">
                    <h3>🔬</h3>
                    <p>LSTM+FinBERT+LLM</p>
                </div>
                """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
                <div class="metric-card">
                    <h3>⚡</h3>
                    <p>Fast & Accurate</p>
                </div>
                """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()