"""Backtest Page - Strategy Backtesting with Auto Date Range Selection"""
import sys
from pathlib import Path

project_root = Path(__file__).parents[1]
sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import date, timedelta

from src.agents.data_agent import DataAgent
from src.agents.langgraph_workflow import StockAnalysisWorkflow
from src.backtest.backtest_engine import BacktestEngine

# Hide Streamlit deploy button
st.markdown("""
<style>
    .stAppDeployButton { display: none !important; }
    header [data-testid="stToolbar"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

def find_backtest_window(workflow, ticker: str, max_days: int = 90, min_signals: int = 5, max_signals: int = 30):
    """
    Auto-find suitable backtest window based on signal density rules.

    Rules:
    - Start from latest trading day
    - Try windows: 30, 45, 60, 90 days
    - Condition: non-HOLD signals >= min_signals AND total signals <= max_signals
    - Return first matching window

    Args:
        workflow: StockAnalysisWorkflow instance
        ticker: stock ticker
        max_days: maximum window size to try
        min_signals: minimum non-HOLD signals required
        max_signals: maximum total signals allowed

    Returns:
        (start_date, end_date, signals_dict) or (None, None, None) if not found
    """
    # Get latest price data to determine available date range
    data_agent = DataAgent()
    price_data = data_agent.get_price_data(ticker, dataset='realtime')

    if price_data.empty:
        return None, None, None

    # Ensure Date column is datetime
    if 'Date' in price_data.columns:
        price_data['Date'] = pd.to_datetime(price_data['Date'])
    else:
        price_data = price_data.reset_index()
        price_data['Date'] = pd.to_datetime(price_data['Date'])

    price_data = price_data.sort_values('Date')
    latest_date = price_data['Date'].max()

    # Try increasing window sizes
    for window_days in [30, 45, 60, 90]:
        if window_days > max_days:
            break

        start_date = latest_date - timedelta(days=window_days)
        start_date_str = start_date.strftime('%Y-%m-%d')
        end_date_str = latest_date.strftime('%Y-%m-%d')

        try:
            # Generate daily signals for this window
            result = workflow.run_daily_signals(ticker, start_date_str, end_date_str)
            signals = result.get('signals', [])

            if not signals:
                continue

            # Count non-HOLD signals
            non_hold_count = sum(1 for s in signals if s['action'] not in ['HOLD'])
            total_count = len(signals)

            # Check conditions
            if non_hold_count >= min_signals and total_count <= max_signals:
                return start_date.strftime('%Y-%m-%d'), end_date_str, result

        except Exception as e:
            continue

    # No suitable window found
    return None, None, None


def render_backtest_page():
    """Render the backtest page with auto date range selection"""
    st.set_page_config(page_title="Backtest", page_icon="📊")
    st.title("📊 Strategy Backtesting")

    # Initialize agents in session state
    if 'workflow' not in st.session_state:
        with st.spinner("Initializing workflow..."):
            st.session_state.workflow = StockAnalysisWorkflow(use_langgraph=False)

    if 'data_agent' not in st.session_state:
        st.session_state.data_agent = DataAgent()

    workflow = st.session_state.workflow
    data_agent = st.session_state.data_agent

    # ==================== Sidebar Parameters ====================
    st.sidebar.header("Backtest Parameters")

    # Stock selection (only 10 supported stocks)
    ticker = st.sidebar.selectbox(
        "Stock Ticker",
        data_agent.SUPPORTED_STOCKS,
        index=data_agent.SUPPORTED_STOCKS.index('AAPL')
    )

    # Initial capital
    initial_capital = st.sidebar.number_input(
        "Initial Capital (¥)",
        min_value=1000,
        max_value=10000000,
        value=100000,
        step=10000,
        format="%d",
        help="Starting cash for backtest"
    )

    # Commission rate
    commission = st.sidebar.number_input(
        "Commission Rate",
        min_value=0.0,
        max_value=0.01,
        value=0.001,
        step=0.0001,
        format="%.4f",
        help="0.001 = 0.1% per trade (buy & sell)"
    )

    # ==================== Auto Window Search & Run ====================
    if st.sidebar.button("🚀 Run Backtest", type="primary", width='stretch'):

        with st.spinner(f"Searching optimal window & running backtest for {ticker}..."):
            # Step 1: Find suitable date window
            start_date, end_date, signals_result = find_backtest_window(
                workflow, ticker,
                max_days=90,
                min_signals=5,
                max_signals=30
            )

            if start_date is None:
                st.error(f"❌ Cannot find suitable window for {ticker}")
                st.warning(f"**建议**: 近3个月内 {ticker} 的非HOLD信号不足5个，建议换一只股票试试")
                return

            # Display window info
            signals = signals_result['signals']
            non_hold_count = sum(1 for s in signals if s['action'] not in ['HOLD'])

            # Step 2: Get price data for this window
            price_data = signals_result.get('price_data')
            if price_data is None or price_data.empty:
                # Fallback: get from data_agent and filter
                price_data = data_agent.get_price_data(ticker, dataset='realtime')
                price_data['Date'] = pd.to_datetime(price_data['Date'])
                mask = (price_data['Date'] >= pd.to_datetime(start_date)) & \
                       (price_data['Date'] <= pd.to_datetime(end_date))
                price_data = price_data.loc[mask].copy()

            # Convert price_data to list of dicts for engine
            price_list = []
            for _, row in price_data.iterrows():
                price_list.append({
                    'date': row['Date'].strftime('%Y-%m-%d'),
                    'open': float(row['Open']),
                    'high': float(row['High']),
                    'low': float(row['Low']),
                    'close': float(row['Close']),
                    'volume': int(row['Volume']) if 'Volume' in row else 0
                })

            # Step 3: Run backtest
            engine = BacktestEngine(initial_capital=initial_capital, commission=commission)

            # Benchmark prices
            benchmark_start = price_list[0]['close'] if price_list else 0
            benchmark_end = price_list[-1]['close'] if price_list else 0

            result = engine.run(
                price_data=price_list,
                signals=signals,
                benchmark_start_price=benchmark_start,
                benchmark_end_price=benchmark_end,
                debug=False
            )

            # Store results in session state
            st.session_state.backtest_result = result
            st.session_state.backtest_prices = price_list
            st.session_state.backtest_signals = signals
            st.session_state.backtest_ticker = ticker
            st.session_state.backtest_window = (start_date, end_date)

    # ==================== Display Results ====================
    if 'backtest_result' in st.session_state and st.session_state.backtest_result:
        result = st.session_state.backtest_result
        prices = st.session_state.backtest_prices
        signals = st.session_state.backtest_signals
        ticker = st.session_state.backtest_ticker
        start_date, end_date = st.session_state.backtest_window

        st.markdown("---")
        st.header(f"📊 Backtest Results: {ticker}")

        # Top info bar: ticker, window, days, non-hold count
        non_hold_count = sum(1 for s in signals if s['action'] not in ['HOLD'])
        st.info(f"**{ticker}** | Window: {start_date} → {end_date} | Days: {len(signals)} | Non-HOLD: {non_hold_count}")

        # ----- Module 1: Performance Metrics -----
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            color = "normal" if result.total_return >= 0 else "inverse"
            st.metric(
                label="Cumulative Return",
                value=f"{result.total_return:.2f}%",
                delta=f"{result.total_return:.2f}%",
            )

        with col2:
            st.metric(
                label="Annual Return",
                value=f"{result.annual_return:.2f}%",
            )

        with col3:
            st.metric(
                label="Max Drawdown",
                value=f"{result.max_drawdown:.2f}%",
                delta=f"-{result.max_drawdown:.2f}%",
            )

        with col4:
            st.metric(
                label="Sharpe Ratio",
                value=f"{result.sharpe_ratio:.2f}",
            )

        with col5:
            st.metric(
                label="Win Rate",
                value=f"{result.win_rate:.1f}%",
                delta=f"{result.winning_trades}/{result.total_trades} trades",
            )

        # ----- Module 2: Equity Curve & K-Line Chart (Side by Side) -----
        st.markdown("---")
        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            st.subheader("📉 Equity Curve")
            df_equity = pd.DataFrame({
                'Date': pd.to_datetime(result.dates),
                'Strategy': result.equity_curve,
                'Benchmark': result.benchmark_equity
            })

            fig_equity = go.Figure()
            fig_equity.add_trace(go.Scatter(
                x=df_equity['Date'],
                y=df_equity['Strategy'],
                mode='lines',
                name='Strategy',
                line=dict(color='#2E86AB', width=2)
            ))
            fig_equity.add_trace(go.Scatter(
                x=df_equity['Date'],
                y=df_equity['Benchmark'],
                mode='lines',
                name='Buy & Hold',
                line=dict(color='#F18F01', width=2, dash='dash')
            ))
            fig_equity.update_layout(
                xaxis_title='Date',
                yaxis_title='Total Value (¥)',
                hovermode='x unified',
                height=400,
                template='plotly_white',
                legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
                margin=dict(l=40, r=20, t=40, b=40)
            )
            st.plotly_chart(fig_equity, width='stretch')

        with col_chart2:
            st.subheader("🕯️ Price Chart")
            df_prices = pd.DataFrame(prices)
            df_prices['date'] = pd.to_datetime(df_prices['date'])

            df_signals = pd.DataFrame(signals)
            df_signals['date'] = pd.to_datetime(df_signals['date'])

            df_merged = pd.merge(df_prices, df_signals[['date', 'action', 'confidence']],
                                 on='date', how='left')
            df_merged['action'] = df_merged['action'].fillna('HOLD')

            buy_signals = df_merged[df_merged['action'].isin(['STRONG_BUY', 'BUY'])]
            sell_signals = df_merged[df_merged['action'].isin(['STRONG_SELL', 'SELL'])]

            fig_candle = go.Figure()
            fig_candle.add_trace(go.Candlestick(
                x=df_prices['date'],
                open=df_prices['open'],
                high=df_prices['high'],
                low=df_prices['low'],
                close=df_prices['close'],
                name='OHLC',
                increasing_line_color='#26A69A',
                decreasing_line_color='#EF5350'
            ))

            if not buy_signals.empty:
                fig_candle.add_trace(go.Scatter(
                    x=buy_signals['date'],
                    y=buy_signals['low'] * 0.98,
                    mode='markers',
                    name='Buy',
                    marker=dict(symbol='triangle-up', size=12, color='#2E7D32',
                                line=dict(width=1, color='#FFFFFF')),
                    text=[f"BUY<br>Price: ${p:.2f}" for p in buy_signals['close']],
                    hoverinfo='text'
                ))

            if not sell_signals.empty:
                fig_candle.add_trace(go.Scatter(
                    x=sell_signals['date'],
                    y=sell_signals['high'] * 1.02,
                    mode='markers',
                    name='Sell',
                    marker=dict(symbol='triangle-down', size=12, color='#C62828',
                                line=dict(width=1, color='#FFFFFF')),
                    text=[f"SELL<br>Price: ${p:.2f}" for p in sell_signals['close']],
                    hoverinfo='text'
                ))

            fig_candle.update_layout(
                xaxis_title='Date',
                yaxis_title='Price (¥)',
                hovermode='x unified',
                height=400,
                template='plotly_white',
                xaxis=dict(rangeslider=dict(visible=False), type="date"),
                legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
                margin=dict(l=40, r=20, t=40, b=40)
            )
            st.plotly_chart(fig_candle, width='stretch')

        # ----- Module 3: Trade History -----
        st.markdown("---")
        st.subheader("📋 Trade History")

        if result.trades:
            trade_data = []
            for i, trade in enumerate(result.trades):
                trade_data.append({
                    'Date': trade.entry_date,
                    'Action': 'BUY' if trade.direction == 1 else 'SELL',
                    'Entry Price': f"¥{trade.entry_price:.2f}",
                    'Exit Price': f"¥{trade.exit_price:.2f}" if trade.exit_price else "-",
                    'Return': f"{trade.return_pct:.2f}%",
                    'Profit': f"¥{trade.profit:.2f}",
                })

            df_trades = pd.DataFrame(trade_data)
            st.dataframe(df_trades, width='stretch', hide_index=True)
        else:
            st.info("No trades executed in this period.")

    else:
        # No results yet - show instructions
        st.info("👈 Please configure parameters in the sidebar and click **Run Backtest** to start.")

        st.markdown("---")
        st.subheader("📖 How It Works")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            ### 1️⃣ Configure
            Select stock, initial capital, and commission rate.
            """)

        with col2:
            st.markdown("""
            ### 2️⃣ Auto Window Search
            System automatically finds optimal date window:
            - 30/45/60/90 day windows
            - ≥5 non-HOLD signals
            - ≤30 total trading days
            """)

        with col3:
            st.markdown("""
            ### 3️⃣ Backtest
            Daily signals generated → Trading simulated → Performance metrics computed.
            """)


if __name__ == "__main__":
    render_backtest_page()