"""LSTM Model Training and Validation Metrics Calculation Module."""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Optional
from loguru import logger

from .lstm_model import LSTMModel, LSTMPredictor


class LSTMValidationDataset(torch.utils.data.Dataset):
    """Validation/Training dataset for computing model metrics."""

    def __init__(
        self,
        data: pd.DataFrame,
        sequence_length: int = 20,
        prediction_days: int = 5
    ):
        self.data = data.reset_index(drop=True)
        self.sequence_length = sequence_length
        self.prediction_days = prediction_days
        self.features = ['Open', 'High', 'Low', 'Close', 'Volume']

        if not all(col in self.data.columns for col in self.features):
            raise ValueError(f"Missing required columns: {self.features}")

        self.scaler = StandardScaler()
        self.scaled_data = self.scaler.fit_transform(self.data[self.features].values)

        close_prices = self.data['Close'].values
        labels = []
        for i in range(sequence_length, len(self.scaled_data) - prediction_days):
            current_price = close_prices[i]
            future_price = close_prices[i + prediction_days]
            return_rate = (future_price - current_price) / current_price
            labels.append(return_rate)

        self.labels = np.array(labels, dtype=np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq_start = idx
        seq_end = idx + self.sequence_length
        sequence = self.scaled_data[seq_start:seq_end]
        label = self.labels[idx]
        return {
            'sequence': torch.FloatTensor(sequence),
            'label': torch.FloatTensor([label])
        }


def _load_stock_csv(
    ticker: str,
    data_dir: str,
    dataset_type: str = 'validation'
) -> pd.DataFrame:
    file_path = Path(data_dir) / f"{ticker}_{dataset_type}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"{dataset_type} data file not found: {file_path}")

    df = pd.read_csv(file_path, parse_dates=['Date'] if 'Date' in pd.read_csv(file_path, nrows=1).columns else None)
    if 'Date' in df.columns:
        df = df.sort_values('Date').reset_index(drop=True)
    return df


def _load_model(model_path: str, device: str = 'cpu') -> Optional[LSTMPredictor]:
    model_file = Path(model_path)
    if not model_file.exists():
        logger.warning(f"LSTM model file not found: {model_file}")
        return None

    model = LSTMModel(input_dim=5, hidden_dim=64, num_layers=2, dropout=0.2, output_dim=1)
    checkpoint = torch.load(model_file, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    predictor = LSTMPredictor(model, device)
    return predictor


def _compute_metrics_from_dataset(
    predictor: LSTMPredictor,
    dataset: LSTMValidationDataset
) -> Dict[str, float]:
    if len(dataset) == 0:
        return {}

    sequences = torch.stack([dataset[i]['sequence'] for i in range(len(dataset))])
    labels = np.array([dataset[i]['label'].item() for i in range(len(dataset))], dtype=np.float32)

    predictions = predictor.predict_batch(sequences)
    predictions = np.array(predictions, dtype=np.float32).reshape(-1)

    mse = float(np.mean((predictions - labels) ** 2))
    mae = float(np.mean(np.abs(predictions - labels)))
    direction_accuracy = float(np.mean(np.sign(predictions) == np.sign(labels)))
    nonzero_labels = labels != 0
    direction_accuracy_nonzero = float(np.mean(np.sign(predictions[nonzero_labels]) == np.sign(labels[nonzero_labels]))) if nonzero_labels.any() else direction_accuracy

    return {
        'mse': mse,
        'mae': mae,
        'direction_accuracy': direction_accuracy,
        'direction_accuracy_nonzero': direction_accuracy_nonzero,
        'samples': len(dataset)
    }


def compute_lstm_model_metrics(
    ticker: str,
    data_dir: str = 'data/historical',
    model_path: str = 'models/lstm_model.pt',
    sequence_length: int = 20,
    prediction_days: int = 5,
    device: str = 'cpu'
) -> Dict[str, Any]:
    predictor = _load_model(model_path, device)
    if predictor is None:
        return {'error': 'Model file not found'}

    metrics = {}
    for dataset_type in ['train', 'validation']:
        try:
            df = _load_stock_csv(ticker, data_dir, dataset_type)
            dataset = LSTMValidationDataset(df, sequence_length, prediction_days)
            dataset_metrics = _compute_metrics_from_dataset(predictor, dataset)
            metrics[dataset_type] = dataset_metrics
        except FileNotFoundError as e:
            logger.warning(str(e))
            metrics[dataset_type] = {'error': str(e)}
        except Exception as e:
            logger.error(f"Failed to compute {dataset_type} metrics: {e}")
            metrics[dataset_type] = {'error': str(e)}

    metrics['model_path'] = str(Path(model_path).absolute())
    return metrics
