"""Qlib Factor Calculation Module"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict
from loguru import logger

# Qlib related imports
try:
    from qlib.contrib.data.handler import Alpha360
    from qlib.data.dataset import DatasetH
    from qlib.data.dataset.loader import DataLoader
    logger.info("Qlib imported successfully")
except ImportError:
    logger.warning("Qlib not installed, using simplified version")


class QlibFactorCalculator:
    """Qlib Factor Calculator"""

    def __init__(self):
        """Initialize factor calculator"""
        self.factors_list = self._get_default_factors()

    def _get_default_factors(self) -> List[str]:
        """
        Get default 158 factor list

        Returns:
            list of factor names
        """
        # list common Qlib factors (simplified version)
        # in practice can load full 158 factors from Qlib config
        common_factors = [
            # momentum factors
            'MA5', 'MA10', 'MA20', 'MA60',
            'EMA5', 'EMA10', 'EMA20',

            # volatility factors
            'STD5', 'STD10', 'STD20',
            'VOL5', 'VOL10', 'VOL20',

            # value factors
            'PE', 'PB', 'PS', 'PCF',

            # quality factors
            'ROE', 'ROA', 'GrossMargin',

            # technical indicators
            'RSI', 'MACD', 'BBANDS',
        ]

        logger.info(f"Loaded {len(common_factors)} factors")
        return common_factors

    def calculate_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical factors

        Args:
            df: raw OHLCV data

        Returns:
            DataFrame with factors
        """
        factor_df = df.copy()

        # moving averages
        for period in [5, 10, 20, 60]:
            factor_df[f'MA{period}'] = df['Close'].rolling(window=period).mean()
            factor_df[f'EMA{period}'] = df['Close'].ewm(span=period).mean()

        # volatility
        for period in [5, 10, 20]:
            factor_df[f'STD{period}'] = df['Close'].rolling(window=period).std()
            factor_df[f'VOL{period}'] = df['Volume'].rolling(window=period).mean()

        # RSI
        factor_df['RSI'] = self._calculate_rsi(df['Close'])

        # MACD
        macd, signal = self._calculate_macd(df['Close'])
        factor_df['MACD'] = macd
        factor_df['MACD_Signal'] = signal

        # Bollinger Bands
        upper, middle, lower = self._calculate_bollinger_bands(df['Close'])
        factor_df['BB_Upper'] = upper
        factor_df['BB_Middle'] = middle
        factor_df['BB_Lower'] = lower

        logger.info(f"Calculated {len(self.factors_list)} factors")
        return factor_df

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _calculate_macd(
        self,
        prices: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> tuple:
        """Calculate MACD indicator"""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal).mean()
        return macd, macd_signal

    def _calculate_bollinger_bands(
        self,
        prices: pd.Series,
        period: int = 20,
        std_dev: int = 2
    ) -> tuple:
        """Calculate Bollinger Bands"""
        middle = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower
