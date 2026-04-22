# Multi-Agent Stock Quantitative Analysis System

This system is based on multi-agent collaboration, simulating the workflow of a small investment research team, integrating technical analysis, sentiment analysis, and report generation into a single automated process.

### Core Features

- **📊 Data Acquisition**: Acquires, cleans, and caches all raw data required for analysis from multiple data sources such as yfinance and Gnewsapi.
- **🔬 Technical Analysis**: LSTM model prediction + Custom technical indicators (RSI/MACD/Bollinger Bands)
- **💭 Sentiment Analysis**: FinBERT financial news sentiment analysis
- **🤖 AI Agents**: LangGraph-based multi-agent workflow (Data/Technical/Sentiment/Fusion/Report)
- **📝 Intelligent Reporting**: HKBU DeepSeek LLM for AI investment analysis reports
- **📈 Backtesting Validation**: Custom BacktestEngine for strategy backtesting
- **🎨 Visualization**: Plotly interactive charts + technical indicators dashboard

## Technology Stack

| Category | Technology | Purpose |
|----------|------------|---------|
| Data Processing | pandas | CSV data loading and processing |
| Deep Learning | PyTorch, LSTM | 5-day price prediction |
| NLP | transformers, FinBERT | Financial sentiment analysis |
| Agent Framework | LangGraph | Multi-agent state machine workflow |
| LLM API | HKBU DeepSeek API | AI investment report generation |
| Backtesting | Custom BacktestEngine | Strategy performance validation |
| Frontend | Streamlit | Web interface and display |
| Visualization | Plotly | Interactive charts and indicators |

## Project Structure

```
multi-agent-quant-system/
├── config/              # Configuration files
├── data/                # Data directory
│   ├── historical/     # Historical price data (train/validation/realtime)
│   ├── fundamental/    # Fundamental data (PE/PB/ROE metrics)
│   └── news/           # News sentiment data
├── src/                # Core source code
│   ├── agents/        # Agent module (Data/Technical/Sentiment/Fusion/Report)
│   ├── llm/           # DeepSeek client for HKBU LLM API
│   ├── lstm/          # LSTM model module (training/prediction)
│   ├── sentiment/     # FinBERT sentiment analysis
│   ├── backtest/      # Custom backtesting engine
│   └── utils/         # Utility functions
├── app/                # Streamlit application
│   ├── main.py        # Main app (English)
│   ├── main_cn.py     # Main app (Chinese)
│   ├── components/    # UI components
│   └── pages/         # Multi-page modules
├── scripts/            # Utility scripts (download_data.py)
├── models/             # Model files (LSTM model, scaler, FinBERT)
├── logs/               # Application logs
├── requirements.txt    # Python dependencies
└── .env                # Environment variables
```

## Quick Start

### 1. Environment Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and configure your API keys:

```bash
cp .env.example .env
```

Edit the `.env` file and add your HKBU GenAI API key and GNews API Key:

```
HKBU_API_KEY=your_api_key_here

GNEWS_API_KEY=your_gnews_api_key_here
```

### 3. Prepare Data

Data files are already included in the repository. If you need to update the data:

```bash
python scripts/download_data.py
```

### 4. Run Streamlit Application

```bash
streamlit run app/Dashboard.py
```

The application will start at `http://localhost:8501`

## Usage Guide

### Quick Start (Complete Analysis in 3 Steps)

1. **Select Stock**: Choose a stock symbol from 10 supported stocks on the home page
2. **Start Analysis**: Click the "🚀 Start Analysis" button and wait for completion (3-10 seconds depending on LLM mode)
3. **View Results**:
   - View complete analysis results on the home page
   - Switch to "📈 Stock Technical Analysis" for detailed indicators and AI reports
   - Switch to "📊 Strategy Backtesting" to validate historical performance (auto-selected date window)

### Main Feature Pages

#### 🏠 Home - Dashboard
- Stock analysis and results display
- Comprehensive display of technical, sentiment, and fundamental factors
- AI fusion decisions and investment recommendations

#### 📈 Stock Technical Analysis
- AI Deep Analysis Report: Automatically generated detailed investment recommendations

#### 📊 Strategy Backtesting
- Historical data backtesting
- Strategy performance visualization
- Backtesting metrics statistics

#### ℹ️ About
- Important disclaimer and risk warnings
- System architecture overview
- Usage help

## System Architecture

```
User inputs stock symbol
    ↓
【Data Loading】→ Load preset CSV data (10 US stocks)
    ↓
【Parallel Processing】
    ├─→ 【Technical Analysis】LSTM prediction + RSI/MACD/Bollinger + LLM interpretation
    └─→ 【Sentiment Analysis】FinBERT news sentiment scoring
    ↓
【Signal Fusion】Weighted fusion of technical + sentiment + fundamental signals
    ↓
【Report Generation】AI generates structured investment recommendations (Template/LLM modes)
    ↓
【Frontend Display】Streamlit multi-page interface with session state persistence

```

## Open Source References

This project references and draws inspiration from the following open source projects:

- [FinBERT](https://huggingface.co/ProsusAI/finbert) - Financial sentiment analysis model
- [LangGraph](https://github.com/langchain-ai/langgraph) - Multi-agent state machine framework
- [Streamlit](https://streamlit.io/) - Python web application framework
- [Plotly](https://plotly.com/python/) - Interactive visualization library

## Disclaimer

⚠️ **This system is for learning and research purposes only and does not constitute any investment advice.**

Stock investment involves risks, and caution is required when entering the market. The system assumes no responsibility for any losses resulting from investment decisions made using this system.

