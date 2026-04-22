"""Data Agent - Responsible for loading preprocessed stock data"""
import pandas as pd
import os
from typing import Dict, Any, Optional
from pathlib import Path
from loguru import logger


class DataAgent:
    """Data Agent - Loads daily data, valuation metrics, and news data"""

    # Supported 10 stocks
    SUPPORTED_STOCKS = [
        "AAPL", "MSFT", "TSLA", "NVDA", "GOOGL",
        "JPM", "AMZN", "XOM", "META", "NFLX"
    ]

    def __init__(
        self,
        historical_dir: str = "data/historical",
        fundamental_path: str = None,
        news_path: str = None
    ):
        """
        Initialize data agent

        Args:
            historical_dir: historical data directory (train/validation/realtime)
            fundamental_path: fundamental data file path
            news_path: news data file path
        """
        self.historical_dir = Path(historical_dir)

        # auto-detect actual data files
        if fundamental_path is None:
            # try to find actual files
            possible_paths = [
                "data/fundamental/fundamental_metrics_20260327.csv",
                "data/fundamental/fundamental.csv"
            ]
            for path in possible_paths:
                if Path(path).exists():
                    fundamental_path = path
                    break
        self.fundamental_path = Path(fundamental_path or "data/fundamental/fundamental.csv")

        if news_path is None:
            # try to find actual files
            possible_paths = [
                "data/news/news_all_10stocks.csv",
                "data/drop/news/news_all_10stocks.csv",
                "data/news/news_2026.csv"
            ]
            for path in possible_paths:
                if Path(path).exists():
                    news_path = path
                    break
        self.news_path = Path(news_path or "data/news/news_2026.csv")

        # check for combined realtime data file
        self.combined_realtime_path = self.historical_dir / "realtime" / "combined_realtime.csv"
        self.use_combined_data = self.combined_realtime_path.exists()

        # cache data
        self._fundamental_cache = None
        self._news_cache = None
        self._price_cache = None

        logger.info(f"DataAgent initialized, data directory: {self.historical_dir}")
        logger.info(f"Realtime data: {'combined file' if self.use_combined_data else 'separate files'}")

    def get_price_data(
        self,
        ticker: str,
        dataset: str = "realtime",
        start_date: str = None,
        end_date: str = None
    ) -> pd.DataFrame:
        """
        Get stock daily price data

        Args:
            ticker: stock ticker
            dataset: dataset type (train/validation/realtime)
            start_date: optional start date filter (YYYY-MM-DD)
            end_date: optional end date filter (YYYY-MM-DD)

        Returns:
            DataFrame containing OHLCV data
        """
        if ticker not in self.SUPPORTED_STOCKS:
            raise ValueError(f"Unsupported stock ticker: {ticker}, supported stocks: {self.SUPPORTED_STOCKS}")

        # if using combined file
        if dataset == "realtime" and self.use_combined_data:
            if self._price_cache is None:
                try:
                    self._price_cache = pd.read_csv(self.combined_realtime_path)
                    if 'Date' in self._price_cache.columns:
                        self._price_cache['Date'] = pd.to_datetime(self._price_cache['Date'])
                    logger.info(f"Loaded combined realtime data: {len(self._price_cache)} rows")
                except Exception as e:
                    logger.error(f"Failed to load combined data: {e}")
                    return pd.DataFrame()

            # filter data for this ticker
            ticker_col = None
            for col in ['Ticker', 'Stock_Code', 'ticker', 'stock_code']:
                if col in self._price_cache.columns:
                    ticker_col = col
                    break

            if ticker_col is None:
                logger.warning("Combined data missing ticker column")
                return pd.DataFrame()

            df = self._price_cache[self._price_cache[ticker_col] == ticker].copy()

            if not df.empty and 'Date' in df.columns:
                # Apply date filters if provided
                if start_date:
                    start_dt = pd.to_datetime(start_date)
                    df = df[df['Date'] >= start_dt]
                if end_date:
                    end_dt = pd.to_datetime(end_date)
                    df = df[df['Date'] <= end_dt]
                df = df.sort_values('Date').reset_index(drop=True)

            logger.info(f"Loaded {ticker} realtime data: {len(df)} rows")
            return df

        # original logic: separate files
        file_path = self.historical_dir / dataset / f"{ticker}.csv"

        if not file_path.exists():
            logger.warning(f"Data file not found: {file_path}")
            return pd.DataFrame()

        df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')

        # Apply date filters if provided
        if start_date or end_date:
            if start_date:
                df = df[df.index >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df.index <= pd.to_datetime(end_date)]

        logger.info(f"Loaded {ticker} {dataset} data: {len(df)} rows")
        return df

    def load_fundamental(self, ticker: str) -> Dict[str, Any]:
        """
        Fetch fundamental data using yfinance in real-time

        Args:
            ticker: stock ticker

        Returns:
            dict containing PE/PB/ROE/Beta/market cap and other metrics
        """
        try:
            import yfinance as yf

            logger.info(f"Fetching fundamental data for {ticker} from yfinance...")

            # create stock object
            stock = yf.Ticker(ticker)

            # get stock info
            info = stock.info

            # extract fundamental data, use defaults as fallback
            result = {
                'PE': self._safe_get_value(info, [
                    'forwardPE', 'trailingPE', 'peRatio'
                ], default_value=20),
                'PB': self._safe_get_value(info, [
                    'priceToBook', 'pbRatio'
                ], default_value=3),
                'ROE': self._safe_get_value(info, [
                    'returnOnEquity', 'roe'
                ], default_value=0.15),
                'Beta': self._safe_get_value(info, [
                    'beta', 'Beta'
                ], default_value=1.0),
                'market_cap': self._safe_get_value(info, [
                    'marketCap', 'marketCapitalization'
                ], default_value=100_000_000_000),  # 100B
                'dividend_yield': self._safe_get_value(info, [
                    'dividendYield', 'dividendRate'
                ], default_value=0.0),
                'revenue_growth': self._safe_get_value(info, [
                    'revenueGrowth', 'revenueQuarterlyGrowth'
                ], default_value=0.0),
                'debt_to_equity': self._safe_get_value(info, [
                    'debtToEquity', 'debtRatio'
                ], default_value=0.0)
            }

            # log successfully fetched data
            logger.info(
                f"Successfully fetched {ticker} fundamental data: "
                f"PE={result['PE']:.1f}, "
                f"PB={result['PB']:.1f}, "
                f"ROE={result['ROE']:.1%}, "
                f"Beta={result['Beta']:.2f}, "
                f"MarketCap={result['market_cap']/1e9:.0f}B"
            )

            return result

        except ImportError as e:
            logger.info(f"yfinance library import failed: {e}, using local data")
            return self._get_fundamental_from_local(ticker)
        except Exception as e:
            logger.info(f"Failed to fetch {ticker} fundamental data from yfinance: {e}, using local data")
            return self._get_fundamental_from_local(ticker)

    def _safe_get_value(self, info: dict, keys: list, default_value: float = None) -> float:
        """
        Safely get value from dict, try multiple possible keys

        Args:
            info: info dict from yfinance
            keys: list of possible key names
            default_value: default value

        Returns:
            extracted value or default
        """
        for key in keys:
            value = info.get(key)
            if value is not None and not (isinstance(value, float) and (value != value)):  # check NaN
                try:
                    return float(value)
                except (ValueError, TypeError):
                    continue
        return default_value if default_value is not None else 0.0

    def _get_fundamental_from_local(self, ticker: str) -> Dict[str, Any]:
        """
        Get fundamental data from local CSV file (fallback)

        Args:
            ticker: stock ticker

        Returns:
            dict containing fundamental metrics
        """
        logger.info(f"Attempting to fetch {ticker} fundamental data from local file...")

        # initialize cache
        if self._fundamental_cache is None:
            if not self.fundamental_path.exists():
                logger.info(f"Fundamental data file not found: {self.fundamental_path}")
                self._fundamental_cache = pd.DataFrame()
            else:
                try:
                    self._fundamental_cache = pd.read_csv(self.fundamental_path)
                    logger.info(f"Loaded fundamental data from local file: {len(self._fundamental_cache)} rows")
                except Exception as e:
                    logger.info(f"Failed to load fundamental data: {e}")
                    self._fundamental_cache = pd.DataFrame()

        # if no data, return empty dict
        if self._fundamental_cache.empty:
            return {}

        # try different column names
        ticker_col = None
        for col in ['Stock_Code', 'Ticker', 'ticker', 'Symbol', 'symbol']:
            if col in self._fundamental_cache.columns:
                ticker_col = col
                break

        if ticker_col is None:
            logger.info("Fundamental data missing ticker column")
            return {}

        row = self._fundamental_cache[self._fundamental_cache[ticker_col] == ticker]

        if row.empty:
            logger.info(f"Fundamental data not found for {ticker}")
            return {}

        # extract common metrics - support different column names
        result = {}

        # PE - possible column names
        for pe_col in ['PE_Ratio', 'PE', 'PE Ratio', 'P/E']:
            if pe_col in row.columns:
                result['PE'] = row.iloc[0].get(pe_col)
                break

        # PB - possible column names
        for pb_col in ['PB_Ratio', 'PB', 'PB Ratio', 'P/B']:
            if pb_col in row.columns:
                result['PB'] = row.iloc[0].get(pb_col)
                break

        # ROE
        for roe_col in ['ROE', 'ROE_Ratio', 'ROE Ratio']:
            if roe_col in row.columns:
                result['ROE'] = row.iloc[0].get(roe_col)
                break

        # Beta
        for beta_col in ['Beta', 'beta']:
            if beta_col in row.columns:
                result['Beta'] = row.iloc[0].get(beta_col)
                break

        # Market Cap
        for mc_col in ['Market_Cap', 'market_cap', 'Market Cap', 'market_capitalization']:
            if mc_col in row.columns:
                result['market_cap'] = row.iloc[0].get(mc_col)
                break

        # Dividend Yield
        for dy_col in ['Dividend_Yield', 'dividend_yield', 'Dividend Yield']:
            if dy_col in row.columns:
                result['dividend_yield'] = row.iloc[0].get(dy_col)
                break

        # log successfully fetched data
        if result:
            logger.info(f"✅ Successfully fetched {ticker} fundamental data from local file")

        return result

    def get_fundamental(self, ticker: str) -> Dict[str, Any]:
        """
        Get valuation metrics (prioritize yfinance, fallback to local file)

        Args:
            ticker: stock ticker

        Returns:
            dict containing PE/PB/ROE and other metrics
        """
        # prioritize yfinance real-time fetch
        return self.load_fundamental(ticker)

    def get_news(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 50
    ) -> pd.DataFrame:
        """
        Get news data

        Args:
            ticker: stock ticker
            start_date: start date (YYYY-MM-DD)
            end_date: end date (YYYY-MM-DD)
            limit: max number of items to return

        Returns:
            DataFrame containing date, title, content
        """
        if self._news_cache is None:
            if not self.news_path.exists():
                logger.warning(f"News data file not found: {self.news_path}")
                self._news_cache = pd.DataFrame()
            else:
                try:
                    self._news_cache = pd.read_csv(self.news_path)
                    if 'Date' in self._news_cache.columns:
                        self._news_cache['Date'] = pd.to_datetime(self._news_cache['Date'])
                    logger.info(f"Loaded news data: {len(self._news_cache)} items")
                except Exception as e:
                    logger.error(f"Failed to load news data: {e}")
                    self._news_cache = pd.DataFrame()

        if self._news_cache.empty:
            return pd.DataFrame()

        # try different column names
        ticker_col = None
        for col in ['Ticker', 'ticker', 'stock', 'Symbol', 'Stock_Code']:
            if col in self._news_cache.columns:
                ticker_col = col
                break

        if ticker_col is None:
            logger.warning("News data missing ticker column")
            return pd.DataFrame()

        # filter news for this ticker
        df = self._news_cache[self._news_cache[ticker_col] == ticker].copy()

        # date filtering
        if start_date:
            df = df[df['Date'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['Date'] <= pd.to_datetime(end_date)]

        # sort by date and limit items
        df = df.sort_values('Date', ascending=False).head(limit)

        logger.info(f"Loaded {ticker} news data: {len(df)} items")
        return df

    def get_market_context(self) -> Dict[str, Any]:
        """
        Get market environment information (for Coordinator decision)

        Returns:
            market environment dict
        """
        return {
            "market_phase": "normal",
            "volatility_level": "medium",
            "data_availability": {
                "technical": True,
                "sentiment": not self._news_cache.empty if self._news_cache is not None else False,
                "fundamental": not self._fundamental_cache.empty if self._fundamental_cache is not None else False
            }
        }

    def load_all_data(self, ticker: str, start_date: str = None, end_date: str = None) -> Dict[str, Any]:
        """
        Load all data for a given ticker

        Args:
            ticker: stock ticker
            start_date: optional start date filter (YYYY-MM-DD)
            end_date: optional end date filter (YYYY-MM-DD)

        Returns:
            dict containing all data
        """
        return {
            "price_data": self.get_price_data(ticker, start_date=start_date, end_date=end_date),
            "fundamental": self.get_fundamental(ticker),
            "news": self.get_news(ticker, start_date=start_date, end_date=end_date),
            "market_context": self.get_market_context()
        }
