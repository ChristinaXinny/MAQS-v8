"""Technical Agent - Technical Analysis Agent (LSTM + Technical Indicators + LLM Interpretation)"""
import pandas as pd
import numpy as np
import torch
import pickle
from pathlib import Path
from typing import Dict, Any, Optional
from loguru import logger

from ..lstm.lstm_model import LSTMModel, LSTMPredictor
from ..lstm.lstm_trainer import train_lstm_for_multiple_stocks
from ..features.technical_indicators import TechnicalIndicators
from ..llm.deepseek_client import DeepSeekClient


class TechnicalAgent:
    """Technical Analysis Agent - Hybrid Enhanced"""

    def __init__(
        self,
        model_path: str = "models/lstm_model.pt",
        llm_client: Optional[DeepSeekClient] = None,
        sequence_length: int = 20,
        device: str = 'cpu'
    ):
        """
        Initialize technical analysis agent

        Args:
            model_path: LSTM model path
            llm_client: LLM client
            sequence_length: LSTM input sequence length
            device: device to run on
        """
        self.sequence_length = sequence_length
        self.device = device
        self.llm_client = llm_client or DeepSeekClient(use_hkbu=True)

        # load LSTM model
        self.model = None
        self.predictor = None
        self._load_model(model_path)

        # technical indicators calculator
        self.indicator_calculator = TechnicalIndicators()

        logger.info("TechnicalAgent initialized")

    def _load_model(self, model_path: str):
        """Load LSTM model (train automatically if not exists)"""
        model_path = Path(model_path)

        if model_path.exists():
            # model exists, load directly
            self._load_existing_model(model_path)
        else:
            # model doesn't exist, train automatically
            logger.warning(f"LSTM model not found: {model_path}")
            logger.info("Starting automatic LSTM model training...")
            self._train_and_load_model(model_path)

    def _load_existing_model(self, model_path: Path):
        """Load existing model"""
        try:
            # create model (input_dim=5: OHLCV)
            self.model = LSTMModel(
                input_dim=5,
                hidden_dim=64,
                num_layers=2,
                dropout=0.2,
                output_dim=1
            )

            # load weights
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.predictor = LSTMPredictor(self.model, self.device)

            # try to load StandardScaler
            self.scaler = self._load_scaler(model_path, checkpoint)

            logger.info(f"LSTM model loaded successfully: {model_path}")
            if self.scaler is not None:
                logger.info("StandardScaler loaded successfully")
            else:
                logger.warning("StandardScaler not found, will use temporary normalization method")

        except Exception as e:
            logger.warning(f"LSTM model loading failed: {e}, will use technical indicators only")
            self.model = None
            self.predictor = None
            self.scaler = None

    def _train_and_load_model(self, model_path: Path):
        """Automatically train and load model"""
        try:
            # read config to get stock list
            from src.utils.config_loader import ConfigLoader
            config = ConfigLoader()
            tickers = config.get_stocks()

            if not tickers:
                logger.error("No stock list found in config, cannot train model")
                return

            logger.info(f"Training LSTM model for stocks: {tickers}")

            # ensure model directory exists
            model_path.parent.mkdir(parents=True, exist_ok=True)

            # call batch training function (merge multiple stocks data)
            success = train_lstm_for_multiple_stocks(
                tickers=tickers,
                data_dir='data/historical',
                model_save_path=str(model_path),
                epochs=50,
                batch_size=32,
                learning_rate=0.001,
                device=self.device
            )

            if success and model_path.exists():
                logger.info(f"Model training completed, loading: {model_path}")
                self._load_existing_model(model_path)
            else:
                logger.error("Model training failed, will use technical indicators only")

        except Exception as e:
            logger.error(f"Automatic training failed: {e}")
            logger.warning("Will use technical indicators only for analysis")

    def _load_scaler(self, model_path: Path, checkpoint: dict) -> Optional[object]:
        """
        Load StandardScaler

        Args:
            model_path: model file path
            checkpoint: model checkpoint dict

        Returns:
            StandardScaler instance or None
        """
        try:
            # method 1: load from path in checkpoint
            scaler_path_str = checkpoint.get('scaler_path')
            if scaler_path_str:
                scaler_path = Path(scaler_path_str)
                if scaler_path.exists():
                    with open(scaler_path, 'rb') as f:
                        scaler = pickle.load(f)
                    return scaler

            # method 2: try loading from same directory as model
            scaler_path = model_path.parent / 'scaler.pkl'
            if scaler_path.exists():
                with open(scaler_path, 'rb') as f:
                    scaler = pickle.load(f)
                return scaler

            # method 3: try inferring from old model filename
            old_scaler_path = Path('models/scaler.pkl')
            if old_scaler_path.exists():
                with open(old_scaler_path, 'rb') as f:
                    scaler = pickle.load(f)
                return scaler

            logger.warning("StandardScaler file not found, will use temporary normalization during prediction")
            return None

        except Exception as e:
            logger.warning(f"Failed to load StandardScaler: {e}")
            return None

    def _calculate_indicators(self, price_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate technical indicators

        Args:
            price_data: price data

        Returns:
            technical indicators dict
        """
        if price_data.empty:
            return {}

        # get latest data row
        close = price_data['Close']
        high = price_data['High']
        low = price_data['Low']

        # calculate various indicators
        indicators = {}

        # RSI
        rsi = self.indicator_calculator.rsi(close)
        indicators['RSI'] = float(rsi.iloc[-1]) if not rsi.empty else None

        # MACD
        macd, signal, hist = self.indicator_calculator.macd(close)
        indicators['MACD'] = float(macd.iloc[-1]) if not macd.empty else None
        indicators['MACD_Signal'] = float(signal.iloc[-1]) if not signal.empty else None
        indicators['MACD_Histogram'] = float(hist.iloc[-1]) if not hist.empty else None

        # Bollinger Bands
        upper, middle, lower = self.indicator_calculator.bollinger_bands(close)
        indicators['BB_Upper'] = float(upper.iloc[-1]) if not upper.empty else None
        indicators['BB_Middle'] = float(middle.iloc[-1]) if not middle.empty else None
        indicators['BB_Lower'] = float(lower.iloc[-1]) if not lower.empty else None
        indicators['BB_Width'] = indicators['BB_Upper'] - indicators['BB_Lower'] if all(x is not None for x in [indicators.get('BB_Upper'), indicators.get('BB_Lower')]) else None

        # Stochastic Oscillator
        k, d = self.indicator_calculator.stochastic_oscillator(high, low, close)
        indicators['Stochastic_K'] = float(k.iloc[-1]) if not k.empty else None
        indicators['Stochastic_D'] = float(d.iloc[-1]) if not d.empty else None

        # ATR (volatility)
        atr = self.indicator_calculator.atr(high, low, close)
        indicators['ATR'] = float(atr.iloc[-1]) if not atr.empty else None

        # momentum indicators
        momentum_5 = close.pct_change(5)
        momentum_10 = close.pct_change(10)
        indicators['Momentum_5D'] = float(momentum_5.iloc[-1]) if not momentum_5.empty else None
        indicators['Momentum_10D'] = float(momentum_10.iloc[-1]) if not momentum_10.empty else None

        # current price
        indicators['Current_Price'] = float(close.iloc[-1])

        return indicators

    def _predict_lstm(self, price_data: pd.DataFrame) -> Optional[float]:
        """
        Predict future 5-day return using LSTM

        Args:
            price_data: price data

        Returns:
            predicted return ratio
        """
        if self.predictor is None:
            return None

        try:
            # prepare data
            df = price_data.tail(self.sequence_length).copy()

            # check required columns
            features = ['Open', 'High', 'Low', 'Close', 'Volume']
            if not all(col in df.columns for col in features):
                logger.warning("Missing required columns in data")
                return None

            # extract OHLCV data
            data = df[features].values

            # use same normalization as training
            if self.scaler is not None:
                # use training scaler for normalization
                normalized = self.scaler.transform(data)
            else:
                # fallback: fit temporary StandardScaler
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                normalized = scaler.fit_transform(data)
                logger.warning("Using temporary normalization (not using training scaler)")

            # convert to tensor
            x = torch.FloatTensor(normalized).unsqueeze(0)  # (1, seq_len, input_dim)

            # predict
            prediction = self.predictor.predict(x)

            # model outputs normalized return prediction
            # training labels are already normalized returns: (future_price - current_price) / current_price
            # so return prediction directly (already in normalized space)
            predicted_return = float(prediction)

            logger.info(f"LSTM predicts future 5-day return: {predicted_return:.4f} ({predicted_return*100:.2f}%)")
            return predicted_return

        except Exception as e:
            logger.warning(f"LSTM prediction failed: {e}")
            return None

    def _rule_based_signal(self, indicators: Dict[str, Any]) -> Dict[str, Any]:
        """
        Rule-based technical signal voting (fallback)

        Args:
            indicators: technical indicators

        Returns:
            signal dict
        """
        signals = []
        confidence_sum = 0

        # RSI signal
        rsi = indicators.get('RSI')
        if rsi is not None:
            if rsi < 30:
                signals.append(('BUY', 0.7, f'RSI oversold({rsi:.1f})'))
            elif rsi > 70:
                signals.append(('SELL', 0.7, f'RSI overbought({rsi:.1f})'))
            elif 45 <= rsi <= 55:
                signals.append(('HOLD', 0.5, f'RSI neutral({rsi:.1f})'))

        # MACD signal
        macd_hist = indicators.get('MACD_Histogram')
        if macd_hist is not None:
            if macd_hist > 0:
                signals.append(('BUY', 0.6, 'MACD golden cross'))
            else:
                signals.append(('SELL', 0.6, 'MACD death cross'))

        # momentum signal
        mom_5 = indicators.get('Momentum_5D')
        if mom_5 is not None:
            if mom_5 > 0.03:  # 5-day gain > 3%
                signals.append(('BUY', 0.7, f'Short-term strength({mom_5*100:.1f}%)'))
            elif mom_5 < -0.03:
                signals.append(('SELL', 0.7, f'Short-term weakness({mom_5*100:.1f}%)'))

        # Bollinger Bands position
        current = indicators.get('Current_Price')
        upper = indicators.get('BB_Upper')
        lower = indicators.get('BB_Lower')
        if all(x is not None for x in [current, upper, lower]):
            if current > upper:
                signals.append(('SELL', 0.6, 'Break above upper band'))
            elif current < lower:
                signals.append(('BUY', 0.6, 'Break below lower band'))

        # voting decision
        if not signals:
            return {
                'signal': 'HOLD',
                'confidence': 0.3,
                'reasons': ['insufficient data, neutral']
            }

        # count by signal type
        from collections import Counter
        vote_counts = Counter([s[0] for s in signals])

        # get most common signal
        final_signal = vote_counts.most_common(1)[0][0]

        # calculate average confidence
        relevant_signals = [s for s in signals if s[0] == final_signal]
        avg_confidence = sum(s[1] for s in relevant_signals) / len(relevant_signals)

        # collect reasons
        reasons = [s[2] for s in relevant_signals]

        return {
            'signal': final_signal,
            'confidence': round(avg_confidence, 2),
            'reasons': reasons
        }

    def analyze(self, price_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform technical analysis

        Args:
            price_data: price data

        Returns:
            technical analysis result
        """
        logger.info("Starting technical analysis...")

        if price_data.empty:
            logger.warning("Price data is empty")
            return {
                'signal': 'HOLD',
                'confidence': 0.0,
                'reasons': ['no data']
            }

        # 1. calculate technical indicators
        indicators = self._calculate_indicators(price_data)

        # 2. LSTM prediction
        lstm_prediction = self._predict_lstm(price_data)

        # 3. LLM interpretation
        try:
            llm_result = self.llm_client.analyze_technical(indicators, lstm_prediction)

            result = {
                'signal': llm_result.get('signal', 'HOLD'),
                'confidence': llm_result.get('confidence', 0.5),
                'reasons': llm_result.get('reasons', []),
                'indicators': indicators,
                'lstm_prediction': lstm_prediction,
                'analysis_method': 'LLM'
            }

            logger.info(f"LLM technical analysis completed: {result['signal']}")
            return result

        except Exception as e:
            logger.warning(f"LLM analysis failed, using rule-based voting: {e}")

            # fallback to rule-based voting
            rule_result = self._rule_based_signal(indicators)

            return {
                'signal': rule_result['signal'],
                'confidence': rule_result['confidence'],
                'reasons': rule_result['reasons'],
                'indicators': indicators,
                'lstm_prediction': lstm_prediction,
                'analysis_method': 'RULE_BASED'
            }
