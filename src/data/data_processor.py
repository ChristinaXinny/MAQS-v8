"""Data Processing Module - Data cleaning, alignment, and preprocessing"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional
from loguru import logger


class DataProcessor:
    """Data Processor"""

    def __init__(self, processed_dir: str = "data/processed"):
        """
        Initialize data processor

        Args:
            processed_dir: processed data save directory
        """
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean data

        Args:
            df: raw data

        Returns:
            cleaned data
        """
        # drop missing values
        df = df.dropna()

        # drop duplicates
        df = df.drop_duplicates()

        # ensure data sorted by date
        df = df.sort_index()

        return df

    def add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add basic features

        Args:
            df: raw data

        Returns:
            data with added features
        """
        # returns
        df['returns'] = df['Close'].pct_change()

        # percentage change
        df['pct_change'] = df['Close'].pct_change() * 100

        return df

    def align_data(
        self,
        data_dict: dict,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Align multi-stock data

        Args:
            data_dict: stock data dict {ticker: DataFrame}
            start_date: start date
            end_date: end date

        Returns:
            aligned data
        """
        # find common date range
        common_index = None

        for ticker, df in data_dict.items():
            if common_index is None:
                common_index = df.index
            else:
                common_index = common_index.intersection(df.index)

        # apply date range
        if start_date:
            common_index = common_index[common_index >= pd.to_datetime(start_date)]
        if end_date:
            common_index = common_index[common_index <= pd.to_datetime(end_date)]

        # align data
        aligned_data = {}
        for ticker, df in data_dict.items():
            aligned_data[ticker] = df.loc[common_index]

        logger.info(f"Data alignment completed, date range: {common_index.min()} to {common_index.max()}")
        return aligned_data

    def process_and_save(
        self,
        ticker: str,
        df: pd.DataFrame,
        save: bool = True
    ) -> pd.DataFrame:
        """
        Process and save data

        Args:
            ticker: stock ticker
            df: raw data
            save: whether to save

        Returns:
            processed data
        """
        # clean data
        df = self.clean_data(df)

        # add features
        df = self.add_features(df)

        # save
        if save:
            file_path = self.processed_dir / f"{ticker}_processed.csv"
            df.to_csv(file_path)
            logger.info(f"Processed data saved: {file_path}")

        return df
