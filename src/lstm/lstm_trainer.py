"""LSTM Model Training Module"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional
import copy
from loguru import logger
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm  # progress bar

from .lstm_model import LSTMModel, LSTMPredictor


class StockDataset(Dataset):
    """Stock dataset (for training)"""

    def __init__(
        self,
        data: pd.DataFrame,
        sequence_length: int = 20,
        prediction_days: int = 5
    ):
        """
        Initialize dataset

        Args:
            data: stock data
            sequence_length: input sequence length
            prediction_days: number of days to predict
        """
        self.data = data
        self.sequence_length = sequence_length
        self.prediction_days = prediction_days

        # prepare features
        self.features = ['Open', 'High', 'Low', 'Close', 'Volume']
        self.scaler = StandardScaler()

        # standardize
        scaled_data = self.scaler.fit_transform(data[self.features].values)
        self.scaled_data = scaled_data

        # calculate labels (future N-day return)
        close_prices = data['Close'].values
        self.labels = []

        for i in range(sequence_length, len(scaled_data) - prediction_days):
            # label: price change rate after N days
            future_price = close_prices[i + prediction_days]
            current_price = close_prices[i]
            return_rate = (future_price - current_price) / current_price
            self.labels.append(return_rate)

        self.labels = np.array(self.labels)

        logger.info(f"Dataset initialized: {len(self.labels)} samples")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        seq_start = idx
        seq_end = idx + self.sequence_length
        sequence = self.scaled_data[seq_start:seq_end]
        label = self.labels[idx]
        return {
            'sequence': torch.FloatTensor(sequence),
            'label': torch.FloatTensor([label])
        }


class LSTMTrainer:
    """LSTM Model Trainer"""

    def __init__(
        self,
        model: LSTMModel,
        learning_rate: float = 0.001,
        device: str = 'cpu'
    ):
        """
        Initialize trainer

        Args:
            model: LSTM model
            learning_rate: learning rate
            device: device to run on
        """
        self.model = model
        self.device = device
        self.model.to(device)

        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None  # store best model weights

    def prepare_sequences(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        sequence_length: int = 20,
        prediction_horizon: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare training sequences

        Args:
            data: data DataFrame
            feature_cols: list of feature column names
            target_col: target column name
            sequence_length: input sequence length
            prediction_horizon: number of days to predict ahead

        Returns:
            (feature tensor, target tensor)
        """
        features = data[feature_cols].values
        target = data[target_col].values

        X, y = [], []

        for i in range(len(data) - sequence_length - prediction_horizon):
            X.append(features[i:i + sequence_length])
            y.append(target[i + sequence_length:i + sequence_length + prediction_horizon].mean())

        X = torch.FloatTensor(np.array(X))
        y = torch.FloatTensor(np.array(y)).unsqueeze(1)

        logger.info(f"Preparing sequences: X shape={X.shape}, y shape={y.shape}")
        return X, y

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        num_epochs: int = 100,
        verbose: bool = True
    ):
        """
        Train model

        Args:
            train_loader: training data loader
            val_loader: validation data loader
            num_epochs: number of training epochs
            verbose: whether to print training info
        """
        for epoch in range(num_epochs):
            # training phase
            self.model.train()
            train_loss = 0

            # use tqdm to show training progress
            train_batches = tqdm(
                train_loader,
                desc=f'Epoch {epoch+1}/{num_epochs} [Train]',
                leave=False,
                unit='batch'
            ) if verbose else train_loader

            for batch in train_batches:
                batch_X = batch['sequence'].to(self.device)
                batch_y = batch['label'].to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()
                if verbose:
                    train_batches.set_postfix({'loss': f'{loss.item():.6f}'})

            train_loss /= len(train_loader)
            self.train_losses.append(train_loss)

            # validation phase
            val_loss = 0
            if val_loader:
                val_loss = self.evaluate_with_progress(val_loader, epoch, num_epochs, verbose)
                self.val_losses.append(val_loss)

                # save best model state
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_model_state = copy.deepcopy(self.model.state_dict())
                    logger.info(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f} (new best)')
                elif verbose and (epoch + 1) % 10 == 0:
                    logger.info(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
            elif verbose and (epoch + 1) % 10 == 0:
                logger.info(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}')

    def evaluate(self, data_loader: DataLoader) -> float:
        """
        Evaluate model

        Args:
            data_loader: data loader

        Returns:
            average loss
        """
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch in data_loader:
                batch_X = batch['sequence'].to(self.device)
                batch_y = batch['label'].to(self.device)
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                total_loss += loss.item()

        return total_loss / len(data_loader)

    def evaluate_with_progress(self, data_loader: DataLoader, epoch: int, num_epochs: int, verbose: bool = True) -> float:
        """
        Evaluate model (with progress bar)

        Args:
            data_loader: data loader
            epoch: current epoch
            num_epochs: total number of epochs
            verbose: whether to show progress

        Returns:
            average loss
        """
        self.model.eval()
        total_loss = 0

        val_batches = tqdm(
            data_loader,
            desc=f'Epoch {epoch+1}/{num_epochs} [Val]',
            leave=False,
            unit='batch'
        ) if verbose else data_loader

        with torch.no_grad():
            for batch in val_batches:
                batch_X = batch['sequence'].to(self.device)
                batch_y = batch['label'].to(self.device)
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                total_loss += loss.item()
                if verbose:
                    val_batches.set_postfix({'loss': f'{loss.item():.6f}'})

        return total_loss / len(data_loader)

    def save_model(self, path: str, scaler=None):
        """
        Save model (including checkpoint and scaler)

        Args:
            path: model save path
            scaler: StandardScaler instance (optional)
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        # save model checkpoint (current model)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }, path)

        # save scaler (if provided)
        if scaler is not None:
            scaler_path = Path(path).parent / 'scaler.pkl'
            import pickle
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            logger.info(f"StandardScaler saved: {scaler_path}")

        logger.info(f"Model saved: {path}")

    def save_best_model(self, path: str, scaler=None):
        """
        Save best model during training (best validation loss)

        Args:
            path: model save path
            scaler: StandardScaler instance (optional)
        """
        if self.best_model_state is None:
            logger.warning("No best model found yet, saving current model")
            self.save_model(path, scaler)
            return

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        # save best model (don't save optimizer as this is inference model)
        torch.save({
            'model_state_dict': self.best_model_state,
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, path)

        # save scaler (if provided)
        if scaler is not None:
            scaler_path = Path(path).parent / 'scaler.pkl'
            import pickle
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            logger.info(f"StandardScaler saved: {scaler_path}")

        logger.info(f"Best model saved: {path} (val_loss={self.best_val_loss:.6f})")

    def load_model(self, path: str):
        """
        Load model

        Args:
            path: model path
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        logger.info(f"Model loaded: {path}")


def load_stock_data(ticker: str, data_dir: str, dataset_type: str = 'train') -> pd.DataFrame:
    """
    Load stock training data

    Args:
        ticker: stock ticker
        data_dir: data directory
        dataset_type: data type ('train' or 'validation')

    Returns:
        DataFrame
    """
    from_path = Path(data_dir) / 'realtime' / f"{ticker}_realtime.csv"

    # try multiple possible locations
    possible_paths = [
        Path(data_dir) / f"{ticker}_{dataset_type}.csv",
        Path(data_dir) / 'realtime' / f"{ticker}_realtime.csv",
        Path(data_dir) / f"{ticker}.csv",
    ]

    for file_path in possible_paths:
        if file_path.exists():
            logger.info(f"Loading {ticker} {dataset_type} data: {file_path}")
            df = pd.read_csv(file_path, parse_dates=['Date'] if 'Date' in pd.read_csv(file_path, nrows=1).columns else None)
            if df.empty:
                continue
            if 'Date' in df.columns:
                df = df.sort_values('Date').reset_index(drop=True)
            return df

    raise FileNotFoundError(f"{dataset_type} data file for {ticker} not found. Tried locations: {possible_paths}")


def train_lstm_for_ticker(
    ticker: str,
    data_dir: str = 'data/historical',
    model_save_path: str = 'models/lstm_model.pt',
    sequence_length: int = 20,
    prediction_days: int = 5,
    batch_size: int = 32,
    epochs: int = 50,
    learning_rate: float = 0.001,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    device: str = None
) -> bool:
    """
    Train LSTM model for a single stock (auto-find data)

    Args:
        ticker: stock ticker
        data_dir: data directory
        model_save_path: model save path
        sequence_length: sequence length
        prediction_days: prediction days
        batch_size: batch size
        epochs: number of epochs
        learning_rate: learning rate
        hidden_dim: hidden dimension
        num_layers: number of LSTM layers
        dropout: dropout rate
        device: device to run on

    Returns:
        whether training succeeded
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    logger.info(f"Starting LSTM training for {ticker}...")
    logger.info(f"Device: {device}, Data directory: {data_dir}")

    try:
        # load training and validation data
        train_df = load_stock_data(ticker, data_dir, 'train')
        val_df = load_stock_data(ticker, data_dir, 'validation')

        logger.info(f"Data loaded successfully: train {len(train_df)} rows, validation {len(val_df)} rows")

        # create datasets
        train_dataset = StockDataset(train_df, sequence_length, prediction_days)
        val_dataset = StockDataset(val_df, sequence_length, prediction_days)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        logger.info(f"Dataset: train {len(train_dataset)} samples, validation {len(val_dataset)} samples")

        # create model
        model = LSTMModel(
            input_dim=5,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            output_dim=1
        ).to(device)

        # create trainer
        trainer = LSTMTrainer(
            model=model,
            learning_rate=learning_rate,
            device=device
        )

        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        # train
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=epochs,
            verbose=True
        )

        # save best model and scaler
        trainer.save_best_model(model_save_path, scaler=train_dataset.scaler)

        final_val_loss = trainer.val_losses[-1] if trainer.val_losses else float('inf')
        logger.info(f"Training completed! Best validation loss: {trainer.best_val_loss:.6f}")
        logger.info(f"Final validation loss: {final_val_loss:.6f}")
        logger.info(f"Best model saved: {model_save_path}")

        return True

    except Exception as e:
        logger.error(f"Training failed: {e}")
        return False


def train_lstm_for_multiple_stocks(
    tickers: List[str],
    data_dir: str = 'data/historical',
    model_save_path: str = 'models/lstm_model.pt',
    sequence_length: int = 20,
    prediction_days: int = 5,
    batch_size: int = 32,
    epochs: int = 50,
    learning_rate: float = 0.001,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    device: str = None
) -> bool:
    """
    Train LSTM model by merging multiple stocks

    Args:
        tickers: list of stock tickers
        data_dir: data directory
        model_save_path: model save path
        sequence_length: sequence length
        prediction_days: prediction days
        batch_size: batch size
        epochs: number of epochs
        learning_rate: learning rate
        hidden_dim: hidden dimension
        num_layers: number of LSTM layers
        dropout: dropout rate
        device: device to run on

    Returns:
        whether training succeeded
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    logger.info(f"Starting batch training LSTM model, number of stocks: {len(tickers)}")
    logger.info(f"Stock list: {tickers}")
    logger.info(f"Device: {device}, Data directory: {data_dir}")

    try:
        # load all stock data
        all_train_data = []
        all_val_data = []

        for ticker in tickers:
            try:
                train_df = load_stock_data(ticker, data_dir, 'train')
                val_df = load_stock_data(ticker, data_dir, 'validation')
                all_train_data.append(train_df)
                all_val_data.append(val_df)
                logger.info(f"  {ticker}: train {len(train_df)} rows, validation {len(val_df)} rows")
            except Exception as e:
                logger.warning(f"  Skipping {ticker}: {e}")

        if not all_train_data:
            logger.error("No available training data")
            return False

        # combine data
        train_df_combined = pd.concat(all_train_data, ignore_index=True)
        val_df_combined = pd.concat(all_val_data, ignore_index=True) if all_val_data else all_train_data[0].iloc[:100]

        logger.info(f"Combined data: train {len(train_df_combined)} rows, validation {len(val_df_combined)} rows")

        # create dataset
        train_dataset = StockDataset(train_df_combined, sequence_length, prediction_days)
        val_dataset = StockDataset(val_df_combined, sequence_length, prediction_days)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        logger.info(f"Dataset: train {len(train_dataset)} samples, validation {len(val_dataset)} samples")

        # create model
        model = LSTMModel(
            input_dim=5,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            output_dim=1
        ).to(device)

        # create trainer
        trainer = LSTMTrainer(
            model=model,
            learning_rate=learning_rate,
            device=device
        )

        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        # train
        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=epochs,
            verbose=True
        )

        # save best model and scaler
        trainer.save_best_model(model_save_path, scaler=train_dataset.scaler)

        final_val_loss = trainer.val_losses[-1] if trainer.val_losses else float('inf')
        logger.info(f"Training completed! Best validation loss: {trainer.best_val_loss:.6f}")
        logger.info(f"Final validation loss: {final_val_loss:.6f}")
        logger.info(f"Best model saved: {model_save_path}")

        return True

    except Exception as e:
        logger.error(f"Batch training failed: {e}")
        return False
