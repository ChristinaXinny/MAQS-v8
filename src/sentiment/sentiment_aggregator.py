"""Sentiment Aggregation Module"""
import pandas as pd
import numpy as np
from typing import Dict, List
from datetime import datetime, timedelta
from loguru import logger


class SentimentAggregator:
    """Sentiment Score Aggregator"""

    def __init__(self):
        """Initialize aggregator"""
        pass

    def aggregate_by_date(
        self,
        news_df: pd.DataFrame,
        date_col: str = 'date',
        sentiment_col: str = 'sentiment_score'
    ) -> Dict[datetime, float]:
        """
        Aggregate sentiment scores by date

        Args:
            news_df: news DataFrame
            date_col: date column name
            sentiment_col: sentiment column name

        Returns:
            mapping of date to average sentiment score
        """
        # ensure date column is datetime type
        news_df[date_col] = pd.to_datetime(news_df[date_col])

        # group by date and calculate average sentiment score
        daily_sentiment = news_df.groupby(date_col)[sentiment_col].mean().to_dict()

        logger.info(f"Date aggregation completed, {len(daily_sentiment)} dates total")
        return daily_sentiment

    def aggregate_by_ticker(
        self,
        news_df: pd.DataFrame,
        ticker_col: str = 'ticker',
        sentiment_col: str = 'sentiment_score'
    ) -> Dict[str, float]:
        """
        Aggregate sentiment scores by ticker

        Args:
            news_df: news DataFrame
            ticker_col: ticker column name
            sentiment_col: sentiment column name

        Returns:
            mapping of ticker to average sentiment score
        """
        ticker_sentiment = news_df.groupby(ticker_col)[sentiment_col].mean().to_dict()

        logger.info(f"Ticker aggregation completed, {len(ticker_sentiment)} tickers total")
        return ticker_sentiment

    def get_recent_sentiment(
        self,
        news_df: pd.DataFrame,
        target_date: datetime,
        window_days: int = 7,
        date_col: str = 'date',
        sentiment_col: str = 'sentiment_score'
    ) -> float:
        """
        Get average sentiment score over recent time window

        Args:
            news_df: news DataFrame
            target_date: target date
            window_days: time window in days
            date_col: date column name
            sentiment_col: sentiment column name

        Returns:
            average sentiment score
        """
        news_df[date_col] = pd.to_datetime(news_df[date_col])

        start_date = target_date - timedelta(days=window_days)
        recent_news = news_df[
            (news_df[date_col] >= start_date) &
            (news_df[date_col] <= target_date)
        ]

        if recent_news.empty:
            logger.warning(f"No news found within {window_days} days before {target_date}")
            return 0.0

        avg_sentiment = recent_news[sentiment_col].mean()
        logger.info(f"Recent {window_days} days average sentiment score: {avg_sentiment:.4f}")

        return avg_sentiment

    def smooth_sentiment(
        self,
        sentiment_series: pd.Series,
        window: int = 3
    ) -> pd.Series:
        """
        Smooth sentiment series (using moving average)

        Args:
            sentiment_series: sentiment series
            window: window size

        Returns:
            smoothed sentiment series
        """
        smoothed = sentiment_series.rolling(window=window, min_periods=1).mean()
        return smoothed
