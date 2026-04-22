"""Data Check Script - Verify data file existence"""
import sys
import io
from pathlib import Path
import pandas as pd

# set output encoding to UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def check_file(file_path: Path, description: str):
    """Check if file exists"""
    if file_path.exists():
        try:
            df = pd.read_csv(file_path)
            print(f"[OK] {description}")
            print(f"   Path: {file_path}")
            print(f"   Size: {len(df)} rows")
            print(f"   Columns: {list(df.columns[:5])}...")
            print()
            return True
        except Exception as e:
            print(f"[FAIL] {description}")
            print(f"   Path: {file_path}")
            print(f"   Error: {e}")
            print()
            return False
    else:
        print(f"[MISSING] {description}")
        print(f"   Path: {file_path}")
        print(f"   File not found")
        print()
        return False

def main():
    print("=" * 60)
    print("Data Files Check")
    print("=" * 60)
    print()

    # check realtime data
    check_file(
        Path("data/historical/realtime/combined_realtime.csv"),
        "Combined realtime data"
    )

    # check fundamental data
    check_file(
        Path("data/fundamental/fundamental_metrics_20260327.csv"),
        "Fundamental data"
    )

    # check news data
    check_file(
        Path("data/news/news_all_10stocks.csv"),
        "News data"
    )

    # check LSTM model
    model_path = Path("models/lstm_model.pt")
    if model_path.exists():
        print(f"[OK] LSTM Model")
        print(f"   Path: {model_path}")
        print()
    else:
        print(f"[MISSING] LSTM Model (will use technical indicators only)")
        print(f"   Path: {model_path}")
        print(f"   Tip: LSTM model will be auto-trained on first run if not found")
        print()

if __name__ == "__main__":
    main()
