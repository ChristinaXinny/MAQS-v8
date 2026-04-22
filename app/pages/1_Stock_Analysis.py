"""Stock Analysis Page"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import ReportAgent and DeepSeekClient
from src.agents.report_agent import ReportAgent
from src.llm.deepseek_client import DeepSeekClient

# Hide Streamlit deploy button
st.markdown("""
<style>
    .stAppDeployButton { display: none !important; }
    header [data-testid="stToolbar"] { display: none !important; }
</style>
""", unsafe_allow_html=True)


def stock_analysis_page():
    """Stock analysis page"""
    # st.title("📈 Stock Technical Analysis")

    # Get data from session state
    if 'analysis_result' not in st.session_state:
        st.warning("Please perform stock analysis on the home page first")
        return

    result = st.session_state['analysis_result']

    if not result:
        st.warning("No analysis data available. Please perform stock analysis on the home page first.")
        return

    # Get last analyzed stock ticker
    ticker = st.session_state.get('last_analyzed_ticker', 'Stock')

    # LLM-generated detailed report
    st.header("🤖 AI Deep Analysis Report")

    # Check if complete data is available for report generation
    if 'sentiment_result' not in result or 'report' not in result:
        st.warning("Complete analysis data (technical, sentiment, fusion) required for LLM report generation")
    else:
        # Directly generate report, no button needed
        with st.spinner("🤖 AI is analyzing data and generating report..."):
            try:
                # Create ReportAgent instance (LLM mode)
                llm_client = DeepSeekClient(use_hkbu=True)
                report_agent = ReportAgent(
                    use_template=False,
                    llm_client=llm_client
                )

                # Generate LLM report
                technical = result.get('technical_result', {})
                sentiment = result.get('sentiment_result', {})
                fusion = result.get('report', {})
                fundamental = result.get('fundamental', {})

                llm_report = report_agent.generate(
                    ticker=ticker,
                    technical=technical,
                    sentiment=sentiment,
                    fusion=fusion,
                    fundamental=fundamental
                )

                # Display LLM-generated report
                st.success("✅ AI analysis report generated successfully!")

                # Investment recommendation card
                st.subheader("💡 Investment Recommendation")
                col1, col2, col3 = st.columns(3)

                with col1:
                    action_emoji = {
                        'STRONG_BUY': '🟢🟢 Strong Buy',
                        'BUY': '🟢 Buy',
                        'HOLD': '🟡 Hold',
                        'SELL': '🔴 Sell',
                        'STRONG_SELL': '🔴🔴 Strong Sell'
                    }.get(llm_report.get('action', 'HOLD'), '⚪ Unknown')
                    st.metric("Action", action_emoji)

                with col2:
                    st.metric("Suggested Position", f"{llm_report.get('position', 30)}%")

                with col3:
                    st.metric("Report Source", llm_report.get('source', 'LLM Generated'))

                # Detailed analysis content
                st.subheader("📝 Detailed Analysis")

                # Use tab to categorize display
                tab1 = st.tabs(["Analysis Reasoning"])[0]
                with tab1:
                    st.markdown("### 📊 Analysis Reasoning")
                    reasoning = llm_report.get('reasoning', 'No detailed reasoning available')
                    st.markdown(reasoning)

                # Report metadata
                st.caption(f"Report generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                st.caption(f"Stock analyzed: {ticker}")
                st.caption(f"Report mode: LLM Deep Analysis")

            except Exception as e:
                st.error(f"❌ LLM report generation failed: {e}")
                st.info("💡 Tips: Possible reasons include:")
                st.info("- API key configuration error or insufficient quota")
                st.info("- Network connection issues")
                st.info("- Incomplete data format")
                st.info("- LLM service temporarily unavailable")

                # Provide fallback option
                if st.button("🔄 Generate simplified report using template mode"):
                    try:
                        template_agent = ReportAgent(use_template=True)
                        template_report = template_agent.generate(
                            ticker=ticker,
                            technical=result.get('technical_result', {}),
                            sentiment=result.get('sentiment_result', {}),
                            fusion=result.get('report', {}),
                            fundamental=result.get('fundamental', {})
                        )
                        st.success("✅ Simplified report generated successfully!")
                        st.json(template_report)
                    except Exception as e2:
                        st.error(f"Template mode also failed: {e2}")


if __name__ == "__main__":
    stock_analysis_page()