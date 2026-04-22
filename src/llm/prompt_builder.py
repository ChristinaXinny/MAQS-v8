"""Prompt Building Module"""
import yaml
import pandas as pd
from pathlib import Path
from typing import Dict, Any
from loguru import logger


class PromptBuilder:
    """Prompt Builder"""

    def __init__(self, prompts_file: str = "config/prompts.yaml"):
        """
        Initialize prompt builder

        Args:
            prompts_file: Prompt configuration file path
        """
        self.prompts_file = Path(prompts_file)
        self.prompts = self._load_prompts()

    def _load_prompts(self) -> Dict[str, str]:
        """Load prompt configuration"""
        if not self.prompts_file.exists():
            logger.warning(f"Prompt configuration file does not exist: {self.prompts_file}")
            return {}

        with open(self.prompts_file, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def build_report_prompt(
        self,
        ticker: str,
        current_price: float,
        lstm_prediction: float,
        rsi: float,
        macd_signal: str,
        sentiment_score: float,
        pe_ratio: float = None,
        pb_ratio: float = None
    ) -> str:
        """
        Build report generation prompt

        Args:
            ticker: Stock ticker
            current_price: Current price
            lstm_prediction: LSTM prediction value
            rsi: RSI indicator
            macd_signal: MACD signal
            sentiment_score: Sentiment score
            pe_ratio: PE ratio
            pb_ratio: PB ratio

        Returns:
            Complete prompt
        """
        template = self.prompts.get('report_generation', self._get_default_template())

        prompt = template.format(
            ticker=ticker,
            current_price=f"{current_price:.2f}",
            date=pd.Timestamp.now().strftime('%Y-%m-%d'),
            lstm_prediction=f"{lstm_prediction:.2f}",
            rsi=f"{rsi:.2f}",
            macd_signal=macd_signal,
            sentiment_score=f"{sentiment_score:.2f}",
            pe_ratio=f"{pe_ratio:.2f}" if pe_ratio else "N/A",
            pb_ratio=f"{pb_ratio:.2f}" if pb_ratio else "N/A"
        )

        return prompt

    def _get_default_template(self) -> str:
        """Get default prompt template"""
        return """
You are a professional stock investment analyst. Please generate an investment recommendation report based on the following data.

## Stock Basic Information
Stock Ticker: {ticker}
Current Price: {current_price}
Analysis Date: {date}

## Technical Analysis
LSTM Prediction Change: {lstm_prediction}%
RSI Indicator: {rsi}
MACD Signal: {macd_signal}

## Sentiment Analysis
Sentiment Score: {sentiment_score} (Range: -1 to 1, negative indicates pessimistic, positive indicates optimistic)

## Fundamental Data
PE Ratio: {pe_ratio}
PB Ratio: {pb_ratio}

## Requirements
1. Based on the above data, provide action recommendation (BUY/SELL/HOLD)
2. Provide confidence index (0-100)
3. Briefly explain reasoning (not exceeding 100 words)
4. Identify major risks (not exceeding 50 words)

Please return in JSON format:
{{
  "action": "BUY/SELL/HOLD",
  "confidence": 0-100,
  "reason": "Reasoning explanation",
  "risk": "Risk warning"
}}
"""
