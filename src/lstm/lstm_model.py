"""LSTM Model Definition"""
import torch
import torch.nn as nn
from loguru import logger


class LSTMModel(nn.Module):
    """LSTM price prediction model"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_dim: int = 1
    ):
        """
        Initialize LSTM model

        Args:
            input_dim: input feature dimension
            hidden_dim: hidden layer dimension
            num_layers: number of LSTM layers
            dropout: dropout rate
            output_dim: output dimension (number of prediction targets)
        """
        super(LSTMModel, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # Fully connected layer
        self.fc = nn.Linear(hidden_dim, output_dim)

        logger.info(f"LSTM model initialized: input_dim={input_dim}, hidden_dim={hidden_dim}, num_layers={num_layers}")

    def forward(self, x):
        """
        Forward pass

        Args:
            x: input tensor, shape=(batch_size, sequence_length, input_dim)

        Returns:
            prediction result, shape=(batch_size, output_dim)
        """
        # LSTM layer
        lstm_out, (h_n, c_n) = self.lstm(x)

        # take output from last time step
        last_output = lstm_out[:, -1, :]

        # Dropout
        last_output = self.dropout(last_output)

        # Fully connected layer
        predictions = self.fc(last_output)

        return predictions

    def get_model_size(self):
        """Get model parameter count"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMPredictor:
    """LSTM predictor"""

    def __init__(self, model: LSTMModel, device: str = 'cpu'):
        """
        Initialize predictor

        Args:
            model: trained LSTM model
            device: device to run on
        """
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

    def predict(self, x: torch.Tensor) -> float:
        """
        Predict

        Args:
            x: input tensor, shape=(1, sequence_length, input_dim)

        Returns:
            prediction value
        """
        with torch.no_grad():
            x = x.to(self.device)
            prediction = self.model(x)
            return prediction.item()

    def predict_batch(self, x: torch.Tensor) -> list:
        """
        Batch prediction

        Args:
            x: input tensor, shape=(batch_size, sequence_length, input_dim)

        Returns:
            list of prediction values
        """
        with torch.no_grad():
            x = x.to(self.device)
            predictions = self.model(x)
            return predictions.cpu().numpy().tolist()
