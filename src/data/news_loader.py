"""News Data Loading Module"""
import pandas as pd
from pathlib import Path
from typing import List, Dict
from loguru import logger


class NewsLoader:
    """News Data Loader"""

    def __init__(self, news_dir: str = "data/news"):
        """
        Initialize news loader

        Args:
            news_dir: news data directory
        """
        self.news_dir = Path(news_dir)

    def load_news(self, file_name: str = "financial_news.csv") -> pd.DataFrame:
        """
        Load news data

        Args:
            file_name: news file name

        Returns:
            news DataFrame, should contain: date, title, ticker columns
        """
        file_path = self.news_dir / file_name

        if not file_path.exists():
            logger.warning(f"News file not found: {file_path}")
            return pd.DataFrame(columns=['date', 'title', 'ticker', 'sentiment'])

        try:
            news_df = pd.read_csv(file_path, parse_dates=['date'])
            logger.info(f"Loaded news data: {len(news_df)} records")
            return news_df

        except Exception as e:
            logger.error(f"Error loading news data: {e}")
            return pd.DataFrame()

    def get_news_by_ticker(
        self,
        ticker: str,
        news_df: pd.DataFrame,
        start_date: str = None,
        end_date: str = None
    ) -> pd.DataFrame:
        """
        Get news for specific ticker

        Args:
            ticker: stock ticker
            news_df: news DataFrame
            start_date: start date
            end_date: end date

        Returns:
            filtered news data
        """
        # filter by ticker
        filtered = news_df[news_df['ticker'] == ticker].copy()

        # filter by date range
        if start_date:
            filtered = filtered[filtered['date'] >= pd.to_datetime(start_date)]
        if end_date:
            filtered = filtered[filtered['date'] <= pd.to_datetime(end_date)]

        logger.info(f"News count for {ticker}: {len(filtered)}")
        return filtered

    def create_sample_news(self, file_name: str = "financial_news.csv"):
        """
        Create sample news data

        Args:
            file_name: file name
        """
        self.news_dir.mkdir(parents=True, exist_ok=True)

        sample_data = {
            'date': pd.date_range('2024-01-01', periods=100),
            'title': [
                'AAPL reports strong quarterly earnings',
                'TSLA faces production challenges',
                'MSFT announces new AI partnership',
                'Tech stocks rally on positive outlook',
                'Market volatility concerns weigh on investors'
            ] * 20,
            'ticker': ['AAPL', 'TSLA', 'MSFT', 'AAPL', 'TSLA'] * 20,
            'sentiment': [0.8, -0.5, 0.6, 0.7, -0.3] * 20
        }

        news_df = pd.DataFrame(sample_data)
        file_path = self.news_dir / file_name
        news_df.to_csv(file_path, index=False)

        logger.info(f"Sample news data created: {file_path}")
