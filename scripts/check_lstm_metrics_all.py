"""Compute LSTM metrics for all 10 stocks and overall statistics"""
from src.lstm.lstm_metrics import compute_lstm_model_metrics
from src.agents.data_agent import DataAgent
import pandas as pd

# Get all supported stocks
data_agent = DataAgent()
tickers = data_agent.SUPPORTED_STOCKS

print("=" * 70)
print("LSTM Model Metrics - All Stocks Summary")
print("=" * 70)

all_train_metrics = []
all_val_metrics = []

for ticker in tickers:
    print(f"\n--- {ticker} ---")
    metrics = compute_lstm_model_metrics(
        ticker=ticker,
        data_dir='data/historical',
        model_path='models/lstm_model.pt'
    )
    
    if 'error' in metrics:
        print(f"Error: {metrics['error']}")
        continue
    
    # Training metrics
    if 'train' in metrics and 'error' not in metrics['train']:
        train = metrics['train']
        print(f"Train: samples={train['samples']}, MSE={train['mse']:.6f}, "
              f"MAE={train['mae']:.4f}, DirAcc={train['direction_accuracy']:.2%}")
        all_train_metrics.append(train)
    
    # Validation metrics
    if 'validation' in metrics and 'error' not in metrics['validation']:
        val = metrics['validation']
        print(f"Val:   samples={val['samples']}, MSE={val['mse']:.6f}, "
              f"MAE={val['mae']:.4f}, DirAcc={val['direction_accuracy']:.2%}")
        all_val_metrics.append(val)

# Compute overall statistics
print("\n" + "=" * 70)
print("OVERALL STATISTICS")
print("=" * 70)

if all_train_metrics:
    train_df = pd.DataFrame(all_train_metrics)
    total_train_samples = int(train_df['samples'].sum())
    print(f"\nTraining Set (Total {len(all_train_metrics)} stocks, {total_train_samples} samples):")
    print(f"  MSE:               {train_df['mse'].mean():.6f} (std: {train_df['mse'].std():.6f})")
    print(f"  MAE:               {train_df['mae'].mean():.4f} (std: {train_df['mae'].std():.4f})")
    print(f"  Direction Accuracy: {train_df['direction_accuracy'].mean():.2%} (std: {train_df['direction_accuracy'].std():.2%})")
    print(f"  Range:             {train_df['direction_accuracy'].min():.2%} ~ {train_df['direction_accuracy'].max():.2%}")

if all_val_metrics:
    val_df = pd.DataFrame(all_val_metrics)
    total_val_samples = int(val_df['samples'].sum())
    print(f"\nValidation Set (Total {len(all_val_metrics)} stocks, {total_val_samples} samples):")
    print(f"  MSE:               {val_df['mse'].mean():.6f} (std: {val_df['mse'].std():.6f})")
    print(f"  MAE:               {val_df['mae'].mean():.4f} (std: {val_df['mae'].std():.4f})")
    print(f"  Direction Accuracy: {val_df['direction_accuracy'].mean():.2%} (std: {val_df['direction_accuracy'].std():.2%})")
    print(f"  Range:             {val_df['direction_accuracy'].min():.2%} ~ {val_df['direction_accuracy'].max():.2%}")

# Weighted average (by sample count)
if all_train_metrics:
    total_samples = sum(m['samples'] for m in all_train_metrics)
    weighted_dir_acc = sum(m['direction_accuracy'] * m['samples'] for m in all_train_metrics) / total_samples
    print(f"\nWeighted Direction Accuracy (by sample count): {weighted_dir_acc:.2%}")

print("\n" + "=" * 70)
