"""Data Fetcher Module - Download stock data using yfinance"""
import yfinance as yf
import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict
from datetime import datetime
from loguru import logger


class DataFetcher:
    """Stock Data Fetcher"""

    def __init__(self, save_dir: str = "data/raw"):
        """
        Initialize data fetcher

        Args:
            save_dir: data save directory
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def fetch_stock_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        save: bool = True
    ) -> pd.DataFrame:
        """
        Download historical data for a single stock

        Args:
            ticker: stock ticker
            start_date: start date (YYYY-MM-DD)
            end_date: end date (YYYY-MM-DD)
            save: whether to save to file

        Returns:
            stock data DataFrame
        """
        logger.info(f"Downloading {ticker} data...")

        try:
            # download data
            data = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                progress=False
            )

            if data.empty:
                logger.warning(f"No data retrieved for {ticker}")
                return pd.DataFrame()

            # save to file
            if save:
                file_path = self.save_dir / f"{ticker}_{start_date}_{end_date}.csv"
                data.to_csv(file_path)
                logger.info(f"Data saved to: {file_path}")

            return data

        except Exception as e:
            logger.error(f"Error downloading {ticker} data: {e}")
            return pd.DataFrame()

    def fetch_multiple_stocks(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str
    ) -> Dict[str, pd.DataFrame]:
        """
        Download data for multiple stocks in batch

        Args:
            tickers: list of stock tickers
            start_date: start date
            end_date: end date

        Returns:
            dict with ticker as key and DataFrame as value
        """
        results = {}

        for ticker in tickers:
            data = self.fetch_stock_data(ticker, start_date, end_date)
            if not data.empty:
                results[ticker] = data

        logger.info(f"Successfully downloaded data for {len(results)}/{len(tickers)} stocks")
        return results

    def load_from_file(self, ticker: str, file_path: str) -> pd.DataFrame:
        """
        Load stock data from file

        Args:
            ticker: stock ticker
            file_path: file path

        Returns:
            stock data DataFrame
        """
        try:
            data = pd.read_csv(file_path, index_col=0, parse_dates=True)
            logger.info(f"Loaded {ticker} data from file: {file_path}")
            return data
        except Exception as e:
            logger.error(f"Error loading file: {e}")
            return pd.DataFrame()
