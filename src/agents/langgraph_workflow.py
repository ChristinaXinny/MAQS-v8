"""LangGraph Workflow - Multi-Agent Stock Analysis System"""
import json
from typing import TypedDict, Annotated, Literal
from operator import add
from loguru import logger

try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    logger.warning("LangGraph not installed, using simplified workflow")


# ============== State Definition ==============
class AnalysisState(TypedDict, total=False):
    """Analysis state"""
    # Input
    stock_code: str
    start_date: str  # optional start date for date-range analysis
    end_date: str  # optional end date for date-range analysis
    # Data
    market_context: dict
    fundamental: dict
    price_data: object  # pd.DataFrame
    news_data: object  # pd.DataFrame
    # Scheduling
    strategy: dict
    # Analysis results
    technical_result: dict
    sentiment_result: dict
    fusion_result: dict
    # Final report
    report: dict
    # Error message
    error: str


# ============== Agent Imports ==============
from .data_agent import DataAgent
from .technical_agent import TechnicalAgent
from .sentiment_agent import SentimentAgent
from .coordinator import CoordinatorAgent
from .fusion_agent import FusionAgent
from .report_agent import ReportAgent
from ..llm.deepseek_client import DeepSeekClient


# ============== LangGraph Workflow ==============
class StockAnalysisWorkflow:
    """Stock analysis workflow"""

    def __init__(
        self,
        llm_client: DeepSeekClient = None,
        use_langgraph: bool = True
    ):
        """
        Initialize workflow

        Args:
            llm_client: LLM client
            use_langgraph: whether to use LangGraph
        """
        self.llm_client = llm_client or DeepSeekClient(use_hkbu=True)
        self.use_langgraph = use_langgraph and LANGGRAPH_AVAILABLE

        # initialize all agents
        self.data_agent = DataAgent()
        self.coordinator = CoordinatorAgent(self.llm_client)
        self.technical_agent = TechnicalAgent(llm_client=self.llm_client)
        self.sentiment_agent = SentimentAgent()
        self.fusion_agent = FusionAgent(self.llm_client)
        self.report_agent = ReportAgent(use_template=True)  # use template engine, no LLM dependency

        if self.use_langgraph:
            self.graph = self._build_langgraph()
            logger.info("LangGraph workflow initialized successfully")
        else:
            logger.info("Using simplified workflow")

    # ============== Node Functions ==============
    def _load_data(self, state: AnalysisState) -> AnalysisState:
        """Load data node"""
        logger.info("=== Node: Load Data ===")

        try:
            ticker = state['stock_code']

            # Get optional date range from state
            start_date = state.get('start_date')
            end_date = state.get('end_date')

            # load all data with optional date filter
            all_data = self.data_agent.load_all_data(ticker, start_date=start_date, end_date=end_date)

            state['price_data'] = all_data['price_data']
            state['news_data'] = all_data['news']
            state['fundamental'] = all_data['fundamental']
            state['market_context'] = all_data['market_context']

            logger.info(f"Data loading completed: price data {len(all_data['price_data'])} rows, "
                       f"news {len(all_data['news'])} items")

        except Exception as e:
            logger.error(f"Data loading failed: {e}")
            state['error'] = f"Data loading failed: {e}"

        return state

    def _coordinate(self, state: AnalysisState) -> AnalysisState:
        """Coordination node"""
        logger.info("=== Node: Coordination Decision ===")

        try:
            result = self.coordinator.analyze(state['market_context'])
            state['strategy'] = result['strategy']

            logger.info(f"Coordination strategy: {state['strategy']['priority']}")

        except Exception as e:
            logger.warning(f"Coordination failed, using default strategy: {e}")
            state['strategy'] = {'priority': 'parallel', 'reason': 'default'}

        return state

    def _analyze_technical(self, state: AnalysisState) -> AnalysisState:
        """Technical analysis node"""
        logger.info("=== Node: Technical Analysis ===")

        try:
            result = self.technical_agent.analyze(state['price_data'])
            state['technical_result'] = result

            logger.info(f"Technical analysis completed: {result.get('signal')}")

        except Exception as e:
            logger.error(f"Technical analysis failed: {e}")
            state['technical_result'] = {'signal': 'HOLD', 'error': str(e)}

        return state

    def _analyze_sentiment(self, state: AnalysisState) -> AnalysisState:
        """Sentiment analysis node"""
        logger.info("=== Node: Sentiment Analysis ===")

        try:
            result = self.sentiment_agent.analyze(state['news_data'])
            state['sentiment_result'] = result

            logger.info(f"Sentiment analysis completed: {result.get('signal')}")

        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            state['sentiment_result'] = {'signal': 'NEUTRAL', 'error': str(e)}

        return state

    def _fuse(self, state: AnalysisState) -> AnalysisState:
        """Fusion decision node"""
        logger.info("=== Node: Fusion Decision ===")

        try:
            result = self.fusion_agent.analyze(
                state['technical_result'],
                state['sentiment_result'],
                state['fundamental']
            )
            state['fusion_result'] = result

            logger.info(f"Fusion decision: {result['fusion_result'].get('action')}")

        except Exception as e:
            logger.error(f"Fusion decision failed: {e}")
            state['fusion_result'] = {
                'fusion_result': {'action': 'HOLD', 'error': str(e)}
            }

        return state

    def _generate_report(self, state: AnalysisState) -> AnalysisState:
        """Report generation node"""
        logger.info("=== Node: Generate Report ===")

        try:
            result = self.report_agent.analyze(
                state['stock_code'],
                state['technical_result'],
                state['sentiment_result'],
                state['fusion_result']['fusion_result'],
                state['fundamental']
            )
            state['report'] = result

            logger.info(f"Report generation completed: {result.get('action')}")

        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            state['report'] = {'action': 'HOLD', 'error': str(e)}

        return state

    # ============== Conditional Edges ==============
    def _route_analysis(self, state: AnalysisState) -> Literal["technical_first", "sentiment_first", "parallel"]:
        """Route based on scheduling strategy"""
        priority = state['strategy'].get('priority', 'parallel')

        if priority == 'technical_first':
            return "technical_first"
        elif priority == 'sentiment_first':
            return "sentiment_first"
        else:
            return "parallel"

    # ============== Build Graph ==============
    def _build_langgraph(self):
        """Build LangGraph"""
        builder = StateGraph(AnalysisState)

        # add nodes
        builder.add_node("load_data", self._load_data)
        builder.add_node("coordinator", self._coordinate)
        builder.add_node("technical", self._analyze_technical)
        builder.add_node("sentiment", self._analyze_sentiment)
        builder.add_node("fusion", self._fuse)
        builder.add_node("report", self._generate_report)

        # set entry point
        builder.set_entry_point("load_data")

        # add edges
        builder.add_edge("load_data", "coordinator")

        # conditional edge: decide based on scheduling strategy
        builder.add_conditional_edges(
            "coordinator",
            self._route_analysis,
            {
                "technical_first": "technical",
                "sentiment_first": "sentiment",
                "parallel": "technical"
            }
        )

        # parallel execution branches
        builder.add_edge("technical", "sentiment")
        builder.add_edge("sentiment", "fusion")

        # complete workflow
        builder.add_edge("fusion", "report")
        builder.add_edge("report", END)

        return builder.compile()

    # ============== Execution Methods ==============
    def run(self, stock_code: str) -> dict:
        """
        Run analysis workflow

        Args:
            stock_code: stock ticker

        Returns:
            analysis result
        """
        logger.info(f"Starting analysis for stock: {stock_code}")

        # initialize state
        initial_state: AnalysisState = {
            'stock_code': stock_code,
            'market_context': {},
            'fundamental': {},
            'price_data': None,
            'news_data': None,
            'strategy': {},
            'technical_result': {},
            'sentiment_result': {},
            'fusion_result': {},
            'report': {},
            'error': ''
        }

        if self.use_langgraph:
            # use LangGraph
            result = self.graph.invoke(initial_state)
        else:
            # simplified workflow
            result = self._run_simple(initial_state)

        return result

    def _run_simple(self, state: AnalysisState) -> AnalysisState:
        """Simplified execution flow (without LangGraph)"""
        # sequential execution
        state = self._load_data(state)
        state = self._coordinate(state)
        state = self._analyze_technical(state)
        state = self._analyze_sentiment(state)
        state = self._fuse(state)
        state = self._generate_report(state)

        return state

    def run_with_date_range(self, stock_code: str, start_date: str, end_date: str) -> dict:
        """
        Run analysis workflow for a specific date range

        Args:
            stock_code: stock ticker
            start_date: start date in 'YYYY-MM-DD' format
            end_date: end date in 'YYYY-MM-DD' format

        Returns:
            analysis result for the specified date range
        """
        logger.info(f"Starting date-range analysis for {stock_code}: {start_date} to {end_date}")

        # initialize state with date range
        initial_state: AnalysisState = {
            'stock_code': stock_code,
            'start_date': start_date,
            'end_date': end_date,
            'market_context': {},
            'fundamental': {},
            'price_data': None,
            'news_data': None,
            'strategy': {},
            'technical_result': {},
            'sentiment_result': {},
            'fusion_result': {},
            'report': {},
            'error': ''
        }

        if self.use_langgraph:
            # use LangGraph
            result = self.graph.invoke(initial_state)
        else:
            # simplified workflow
            result = self._run_simple(initial_state)

        return result

    def run_daily_signals(self, stock_code: str, start_date: str, end_date: str) -> dict:
        """
        Generate daily trading signals for each day in the date range (for backtesting)

        This method iterates through each trading day, using data available up to that day
        to generate a signal. Returns a list of daily signals.

        Args:
            stock_code: stock ticker
            start_date: start date in 'YYYY-MM-DD' format
            end_date: end date in 'YYYY-MM-DD' format

        Returns:
            dict containing:
                - 'signals': list of daily signal dicts with keys:
                    'date', 'action', 'confidence', 'reasoning'
                - 'price_data': the price data used (optional)
                - 'metadata': summary info
        """
        import pandas as pd
        from datetime import datetime

        logger.info(f"Generating daily signals for {stock_code}: {start_date} to {end_date}")

        # Step 1: Load all price data (full historical window)
        full_price_data = self.data_agent.get_price_data(stock_code, dataset='realtime')
        if full_price_data.empty:
            logger.error(f"No price data for {stock_code}")
            return {'signals': [], 'error': 'No price data'}

        # Ensure Date column is datetime and sorted
        if 'Date' in full_price_data.columns:
            full_price_data['Date'] = pd.to_datetime(full_price_data['Date'])
        else:
            full_price_data = full_price_data.reset_index()
            full_price_data['Date'] = pd.to_datetime(full_price_data['Date'])
        full_price_data = full_price_data.sort_values('Date').reset_index(drop=True)

        # Filter date range
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        date_mask = (full_price_data['Date'] >= start_dt) & (full_price_data['Date'] <= end_dt)
        window_price_data = full_price_data.loc[date_mask].copy()
        trading_dates = window_price_data['Date'].tolist()

        if window_price_data.empty:
            logger.warning(f"No price data in range {start_date} to {end_date}")
            return {'signals': [], 'error': 'No price data in range'}

        logger.info(f"Processing {len(trading_dates)} trading days")

        # Step 2: Load all news data once (up to end_date)
        news_data = self.data_agent.get_news(stock_code, end_date=end_date)
        logger.info(f"Loaded {len(news_data)} news items")

        # Step 3: Load fundamental data once (static)
        fundamental = self.data_agent.get_fundamental(stock_code)
        logger.info(f"Loaded fundamental data")

        # Step 4: Generate signal for each day
        signals = []
        lookback_days = 60  # use 60-day window for technical analysis

        for idx, current_date in enumerate(trading_dates):
            current_date_str = current_date.strftime('%Y-%m-%d')

            if idx % 20 == 0:
                logger.info(f"Progress: {idx+1}/{len(trading_dates)} ({((idx+1)/len(trading_dates)*100):.1f}%)")

            try:
                # Get historical price window up to current_date (from full data)
                # Use data from full_price_data but only up to current_date
                historical_window = full_price_data[full_price_data['Date'] <= current_date].copy()
                historical_window = historical_window.tail(lookback_days)

                # Need at least 20 days for reliable technical indicators
                if len(historical_window) < 20:
                    signals.append({
                        'date': current_date_str,
                        'action': 'HOLD',
                        'confidence': 0.0,
                        'reasoning': 'Insufficient historical data (< 20 days)'
                    })
                    continue

                # Filter news up to current_date
                if not news_data.empty:
                    relevant_news = news_data[news_data['Date'] <= current_date].copy()
                    relevant_news = relevant_news.tail(20)  # use last 20 news items
                else:
                    relevant_news = pd.DataFrame()

                # Run analysis agents
                tech_result = self.technical_agent.analyze(historical_window)
                sent_result = self.sentiment_agent.analyze(relevant_news)
                fusion_result = self.fusion_agent.analyze(tech_result, sent_result, fundamental)

                # Extract action and confidence
                if isinstance(fusion_result, dict) and 'fusion_result' in fusion_result:
                    fusion_data = fusion_result['fusion_result']
                    if isinstance(fusion_data, dict):
                        action = fusion_data.get('action', 'HOLD')
                        fusion_score = fusion_data.get('fusion_score', 0.0)
                        reasoning = fusion_data.get('reasoning', '')
                    else:
                        action = 'HOLD'
                        fusion_score = 0.0
                        reasoning = 'Invalid fusion result'
                else:
                    action = 'HOLD'
                    fusion_score = 0.0
                    reasoning = 'Invalid fusion result format'

                # Normalize fusion_score to confidence [0, 1]
                # fusion_score range: [-2, 2] → confidence: [0, 1]
                confidence = (fusion_score + 2) / 4.0 if fusion_score is not None else 0.5
                confidence = max(0.0, min(1.0, confidence))

                signals.append({
                    'date': current_date_str,
                    'action': action,
                    'confidence': float(confidence),
                    'fusion_score': float(fusion_score) if fusion_score is not None else 0.0,
                    'reasoning': reasoning[:200] if reasoning else ''  # truncate
                })

            except Exception as e:
                logger.error(f"Failed to generate signal for {current_date_str}: {e}")
                signals.append({
                    'date': current_date_str,
                    'action': 'HOLD',
                    'confidence': 0.0,
                    'reasoning': f'Error: {str(e)}'
                })

        logger.info(f"✓ Generated {len(signals)} daily signals")
        print(f"\n[SUMMARY] Generated {len(signals)} signals from {trading_dates[0].strftime('%Y-%m-%d')} to {trading_dates[-1].strftime('%Y-%m-%d')}")
        print(f"[SUMMARY] Signal distribution:")
        for action in ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL']:
            count = sum(1 for s in signals if s['action'] == action)
            print(f"  {action}: {count}")

        return {
            'signals': signals,
            'ticker': stock_code,
            'start_date': start_date,
            'end_date': end_date,
            'total_days': len(signals),
            'price_data': window_price_data,  # window data only (not full history)
            'metadata': {
                'method': 'run_daily_signals',
                'lookback_days': lookback_days,
                'total_trading_days': len(trading_dates)
            }
        }
