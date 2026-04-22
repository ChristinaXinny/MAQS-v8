"""About Page - Multi-Agent Stock Analysis System"""
import streamlit as st

# Hide Streamlit deploy button
st.markdown("""
<style>
    .stAppDeployButton { display: none !important; }
    header [data-testid="stToolbar"] { display: none !important; }
    
    /* Warning card styling */
    .warning-card {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 8px 32px rgba(238, 90, 36, 0.3);
    }
    
    .warning-title {
        font-size: 1.8rem;
        font-weight: bold;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .warning-text {
        font-size: 1.1rem;
        line-height: 1.6;
        opacity: 0.95;
    }
    
    /* System info card */
    .info-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    
    .info-title {
        font-size: 1.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    
    /* Feature badge */
    .feature-badge {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        font-size: 0.85rem;
    }
    
    /* Version footer */
    .version-footer {
        text-align: center;
        color: #666;
        font-size: 0.9rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #eee;
    }
</style>
""", unsafe_allow_html=True)


def about_page():
    """About page with system overview and prominent disclaimer"""
    
    # Page header
    st.markdown("<h1 style='text-align: center; color: #1f2937; margin-bottom: 0.5rem;'>📈 Multi-Agent Stock Analysis System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #6b7280; font-size: 1.1rem; margin-bottom: 2rem;'>AI-Powered Quantitative Investment Analysis Platform</p>", unsafe_allow_html=True)
    
    # ============ DISCLAIMER SECTION (Prominent) ============
    st.markdown("""
    <div class="warning-card">
        <div class="warning-title">
            <span style="font-size: 2rem;">⚠️</span>
            <span>IMPORTANT DISCLAIMER</span>
        </div>
        <div class="warning-text">
            <p><strong>This system is for educational and research purposes ONLY.</strong></p>
            <p>It does NOT constitute investment advice, recommendations, or solicitation to buy/sell any securities.</p>
            <br>
            <p><strong>Key Points:</strong></p>
            <ul style="margin-left: 1.5rem; line-height: 1.8;">
                <li>Past performance does not guarantee future results</li>
                <li>Stock investments involve substantial risk, including possible loss of principal</li>
                <li>AI-generated signals and reports are experimental and may contain errors</li>
                <li>Always consult qualified financial advisors before making investment decisions</li>
                <li>The developers assume NO responsibility for any losses incurred from using this system</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ============ SYSTEM OVERVIEW ============
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 16px; padding: 1.5rem; color: white; height: 100%;">
            <h3 style="margin: 0 0 1rem 0; font-size: 1.3rem;">🤖 Multi-Agent Architecture</h3>
            <p style="opacity: 0.9; line-height: 1.6; margin-bottom: 1rem;">
                Collaborative AI agents work together to analyze stocks from multiple dimensions:
            </p>
            <div style="display: flex; flex-wrap: wrap; gap: 0.5rem;">
                <span class="feature-badge">DataAgent</span>
                <span class="feature-badge">TechnicalAgent</span>
                <span class="feature-badge">SentimentAgent</span>
                <span class="feature-badge">FusionAgent</span>
                <span class="feature-badge">ReportAgent</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); border-radius: 16px; padding: 1.5rem; color: white; height: 100%;">
            <h3 style="margin: 0 0 1rem 0; font-size: 1.3rem;">🧠 AI & Deep Learning</h3>
            <p style="opacity: 0.9; line-height: 1.6; margin-bottom: 1rem;">
                State-of-the-art models for pattern recognition and sentiment analysis:
            </p>
            <div style="display: flex; flex-wrap: wrap; gap: 0.5rem;">
                <span class="feature-badge">LSTM Price Prediction</span>
                <span class="feature-badge">FinBERT Sentiment</span>
                <span class="feature-badge">HKBU DeepSeek LLM</span>
                <span class="feature-badge">158 Technical Indicators</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Technical details in expanders
    with st.expander("🔧 Technical Details & Data Sources", expanded=False):
        tech_col1, tech_col2 = st.columns(2)
        
        with tech_col1:
            st.subheader("Data & Models")
            st.markdown("""
            - **Data Source**: Preset historical CSV files (10 US stocks)
            - **Supported Stocks**: AAPL, MSFT, TSLA, NVDA, GOOGL, JPM, AMZN, XOM, META, NFLX
            - **LSTM Model**: PyTorch-based, 5-day price prediction
            - **Input Features**: 20-day OHLCV sequences
            - **Sentiment**: FinBERT for financial news analysis
            """)
        
        with tech_col2:
            st.subheader("Workflow & Stack")
            st.markdown("""
            - **Agent Framework**: LangGraph state machine workflow
            - **LLM Integration**: HKBU DeepSeek API for report generation
            - **Backtesting**: Custom BacktestEngine (not Backtrader)
            - **Visualization**: Plotly + Streamlit
            - **Signal Fusion**: Rule-based weighted fusion with conflict detection
            """)
    
    with st.expander("📊 How It Works", expanded=False):
        st.markdown("""
        **Analysis Pipeline:**
        
        1. **Data Loading** → Load historical price data from local CSV files
        2. **Technical Analysis** → LSTM prediction + RSI, MACD, Bollinger indicators
        3. **Sentiment Analysis** → FinBERT scores on market news
        4. **Signal Fusion** → Multi-dimensional signal weighting and conflict resolution
        5. **Report Generation** → AI-generated investment recommendations (Template or LLM mode)
        6. **Backtest Validation** → Evaluate strategy performance on historical data
        
        **Output Signals:** STRONG_BUY | BUY | HOLD | SELL | STRONG_SELL
        """)
    
    # Footer
    st.markdown("""
    <div class="version-footer">
        <p><strong>COMP7065 Course Project</strong></p>
        <p>Version 2.1.0 | Last Updated: 2026-04-21</p>
        <p style="font-size: 0.8rem; color: #999; margin-top: 0.5rem;">
            Powered by PyTorch · Transformers · LangGraph · Streamlit · Plotly
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    about_page()
