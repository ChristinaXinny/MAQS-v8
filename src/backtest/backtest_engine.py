"""Backtest Engine - Simulates trading based on signals"""
import pandas as pd
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from loguru import logger


@dataclass
class Trade:
    """Represents a single trade"""
    entry_date: str
    exit_date: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    direction: int = 1  # 1 for long, -1 for short (currently only long)
    profit: float = 0.0  # absolute profit
    return_pct: float = 0.0  # return percentage
    holding_days: int = 0


@dataclass
class BacktestResult:
    """Complete backtest result"""
    initial_capital: float
    final_value: float
    total_return: float  # percentage
    annual_return: float  # percentage
    max_drawdown: float  # percentage (positive number)
    sharpe_ratio: float
    win_rate: float  # percentage
    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win: float
    avg_loss: float
    profit_factor: float  # gross profit / gross loss
    
    # Time series data for plotting
    equity_curve: List[float] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    daily_returns: List[float] = field(default_factory=list)
    
    # Benchmark data
    benchmark_equity: List[float] = field(default_factory=list)
    
    # Trades list
    trades: List[Trade] = field(default_factory=list)


class BacktestEngine:
    """
    Backtest engine that simulates trading based on signals
    
    Trading rules:
    - BUY/STRONG_BUY: Buy with all available cash
    - SELL/STRONG_SELL: Sell all holdings
    - HOLD: No action
    - Commission applied to both sides
    """
    
    def __init__(self, initial_capital: float = 100000.0, commission: float = 0.001):
        """
        Initialize backtest engine
        
        Args:
            initial_capital: starting cash
            commission: commission rate (e.g., 0.001 = 0.1%)
        """
        self.initial_capital = initial_capital
        self.commission = commission
        
    def run(
        self,
        price_data: List[Dict[str, Any]],
        signals: List[Dict[str, Any]],
        benchmark_start_price: Optional[float] = None,
        benchmark_end_price: Optional[float] = None,
        debug: bool = False
    ) -> BacktestResult:
        """
        Run backtest simulation

        Args:
            price_data: list of price dicts with date, open, high, low, close
            signals: list of signal dicts with date, action, confidence
            benchmark_start_price: price at start for buy-and-hold benchmark
            benchmark_end_price: price at end for buy-and-hold benchmark
            debug: enable debug output

        Returns:
            BacktestResult object
        """
        # Convert to DataFrame
        df_prices = pd.DataFrame(price_data)
        df_signals = pd.DataFrame(signals)

        print(f"[DEBUG] Price data columns: {df_prices.columns.tolist()}")
        print(f"[DEBUG] Price data sample:\n{df_prices.head()}")
        print(f"[DEBUG] Signals columns: {df_signals.columns.tolist()}")
        print(f"[DEBUG] Signals sample:\n{df_signals.head()}")
        print(f"[DEBUG] Signal actions: {df_signals['action'].value_counts().to_dict() if 'action' in df_signals.columns else 'N/A'}")

        if df_prices.empty:
            raise ValueError("Price data is empty")

        # Ensure date columns are datetime
        df_prices['date'] = pd.to_datetime(df_prices['date'])
        df_signals['date'] = pd.to_datetime(df_signals['date'])

        if debug:
            print("\n[DEBUG] Price data sample:")
            print(df_prices.head())
            print("\n[DEBUG] Signals data sample:")
            print(df_signals.head())
            print(f"\n[DEBUG] Price date range: {df_prices['date'].min()} to {df_prices['date'].max()}")
            print(f"[DEBUG] Signal date range: {df_signals['date'].min()} to {df_signals['date'].max()}")

        # Merge prices and signals on date
        df = pd.merge(
            df_prices,
            df_signals[['date', 'action', 'confidence']],
            on='date',
            how='left'
        )

        # Check for unmatched dates (should be none if data is aligned)
        unmatched = df[df['action'].isna()]
        if not unmatched.empty and debug:
            print(f"\n[WARNING] {len(unmatched)} dates have no signal (will default to HOLD)")
            print(unmatched[['date']].head())

        # Fill missing signals with HOLD
        df['action'] = df['action'].fillna('HOLD')
        df['confidence'] = df['confidence'].fillna(0.0)

        # Sort by date
        df = df.sort_values('date').reset_index(drop=True)

        if debug:
            print(f"\n[DEBUG] Merged dataframe has {len(df)} rows")
            print("[DEBUG] Signal value counts:")
            print(df['action'].value_counts())
            print("\n[DEBUG] First few rows after merge:")
            print(df[['date', 'close', 'action', 'confidence']].head(10))

        logger.info(f"Running backtest over {len(df)} trading days")

        # Initialize account state
        cash = self.initial_capital
        shares = 0
        equity_curve = [self.initial_capital]
        dates = [df.iloc[0]['date'].strftime('%Y-%m-%d')]
        daily_returns = [0.0]
        trades = []
        current_trade = None

        # For max drawdown calculation
        peak_equity = self.initial_capital

        # Process each day
        for idx, row in df.iterrows():
            current_date = row['date'].strftime('%Y-%m-%d')
            current_price = row['close']
            action = row['action']

            if debug and (action in ['STRONG_BUY', 'BUY', 'STRONG_SELL', 'SELL']):
                print(f"[TRADE] Day {idx+1}/{len(df)}: {current_date} | Action: {action} | Price: {current_price:.2f} | Cash: {cash:.2f} | Shares: {shares:.2f}")

            # Execute trading logic
            if action in ['STRONG_BUY', 'BUY'] and shares == 0:
                # Buy: use all cash
                buy_amount = cash * (1 - self.commission)
                shares = buy_amount / current_price
                cash = 0

                # Record trade entry
                current_trade = Trade(
                    entry_date=current_date,
                    entry_price=current_price,
                    direction=1,
                    holding_days=0
                )
                if debug:
                    print(f"[BUY] {current_date}: Bought {shares:.4f} shares at {current_price:.2f}, trade value: {buy_amount:.2f}")

            elif action in ['STRONG_SELL', 'SELL'] and shares > 0:
                # Sell: sell all shares
                sell_value = shares * current_price * (1 - self.commission)
                cash = sell_value

                # Record trade exit
                if current_trade:
                    current_trade.exit_date = current_date
                    current_trade.exit_price = current_price
                    current_trade.holding_days = len(trades) + 1 if trades else 1
                    # Calculate profit
                    if current_trade.direction == 1:  # long
                        current_trade.profit = (current_price - current_trade.entry_price) * shares
                        current_trade.return_pct = (current_price - current_trade.entry_price) / current_trade.entry_price * 100
                    if debug:
                        print(f"[SELL] {current_date}: Sold {shares:.4f} shares at {current_price:.2f}")
                        print(f"[SELL] Trade P&L: ${current_trade.profit:.2f} ({current_trade.return_pct:.2f}%)")
                    trades.append(current_trade)
                    current_trade = None

                shares = 0
                if debug:
                    logger.debug(f"{current_date}: SELL, cash = {cash:.2f}")

            # Calculate current equity
            equity = cash + shares * current_price
            equity_curve.append(equity)
            dates.append(current_date)

            # Calculate daily return
            if len(equity_curve) > 1:
                daily_ret = (equity - equity_curve[-2]) / equity_curve[-2]
                daily_returns.append(daily_ret)
            else:
                daily_returns.append(0.0)

            # Update peak for drawdown
            if equity > peak_equity:
                peak_equity = equity

        # Close any open position at the end
        if shares > 0 and current_trade:
            last_price = df.iloc[-1]['close']
            sell_value = shares * last_price * (1 - self.commission)
            cash = sell_value
            current_trade.exit_date = df.iloc[-1]['date'].strftime('%Y-%m-%d')
            current_trade.exit_price = last_price
            current_trade.holding_days = len(df) - df[df['date'] == pd.to_datetime(current_trade.entry_date)].index[0]
            if current_trade.direction == 1:
                current_trade.profit = (last_price - current_trade.entry_price) * shares
                current_trade.return_pct = (last_price - current_trade.entry_price) / current_trade.entry_price * 100
            if debug:
                print(f"[AUTO-SELL] End of backtest: Sold at {last_price:.2f}, P&L: ${current_trade.profit:.2f}")
            trades.append(current_trade)

        # Calculate final equity
        final_equity = cash if shares == 0 else equity_curve[-1]

        # Calculate benchmark (buy and hold)
        if benchmark_start_price is None:
            benchmark_start_price = df.iloc[0]['close']
        if benchmark_end_price is None:
            benchmark_end_price = df.iloc[-1]['close']

        benchmark_return = (benchmark_end_price - benchmark_start_price) / benchmark_start_price
        benchmark_equity = [
            self.initial_capital * (1 + benchmark_return * (i / (len(df) - 1)))
            for i in range(len(df))
        ]

        # Calculate performance metrics
        total_return_pct = (final_equity - self.initial_capital) / self.initial_capital * 100

        # Annualized return
        n_days = len(df)
        if n_days > 1:
            annual_return = ((1 + total_return_pct / 100) ** (252 / n_days) - 1) * 100
        else:
            annual_return = 0.0

        # Maximum drawdown
        max_drawdown = 0.0
        peak = self.initial_capital
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            drawdown = (peak - eq) / peak * 100
            if drawdown > max_drawdown:
                max_drawdown = drawdown

        # Sharpe ratio
        if len(daily_returns) > 1:
            mean_daily_return = pd.Series(daily_returns).mean()
            std_daily_return = pd.Series(daily_returns).std()
            if std_daily_return > 0:
                sharpe_ratio = (mean_daily_return / std_daily_return) * (252 ** 0.5)
            else:
                sharpe_ratio = 0.0
        else:
            sharpe_ratio = 0.0

        # Win rate
        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t.return_pct > 0)
        losing_trades = total_trades - winning_trades
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0

        # Average win/loss
        wins = [t.return_pct for t in trades if t.return_pct > 0]
        losses = [t.return_pct for t in trades if t.return_pct <= 0]
        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0

        # Profit factor
        gross_profit = sum(t.profit for t in trades if t.profit > 0)
        gross_loss = abs(sum(t.profit for t in trades if t.profit < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        if debug:
            print(f"\n[DEBUG] Backtest Summary:")
            print(f"  Total days processed: {len(df)}")
            print(f"  Total trades: {total_trades}")
            print(f"  Winning trades: {winning_trades}")
            print(f"  Losing trades: {losing_trades}")
            print(f"  Final equity: {final_equity:.2f}")
            print(f"  Total return: {total_return_pct:.2f}%")
            for i, trade in enumerate(trades):
                print(f"  Trade {i+1}: {trade.entry_date} -> {trade.exit_date} | Entry: {trade.entry_price:.2f} | Exit: {trade.exit_price:.2f} | Return: {trade.return_pct:.2f}%")

        logger.info(
            f"Backtest completed: Return={total_return_pct:.2f}%, "
            f"Trades={total_trades}, WinRate={win_rate:.1f}%, "
            f"MaxDD={max_drawdown:.2f}%, Sharpe={sharpe_ratio:.2f}"
        )

        return BacktestResult(
            initial_capital=self.initial_capital,
            final_value=final_equity,
            total_return=total_return_pct,
            annual_return=annual_return,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe_ratio,
            win_rate=win_rate,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            equity_curve=equity_curve[1:],  # Remove initial capital (duplicate)
            dates=dates[1:],
            daily_returns=daily_returns[1:],
            benchmark_equity=benchmark_equity,
            trades=trades
        )


def calculate_metrics_from_returns(daily_returns: List[float], initial_capital: float) -> Dict[str, float]:
    """
    Calculate performance metrics from daily returns
    
    Args:
        daily_returns: list of daily return fractions (e.g., 0.01 for 1%)
        initial_capital: starting capital
    
    Returns:
        Dict of metrics
    """
    if not daily_returns:
        return {
            'total_return': 0.0,
            'annual_return': 0.0,
            'max_drawdown': 0.0,
            'sharpe_ratio': 0.0,
            'win_rate': 0.0
        }
    
    # Calculate equity curve
    equity = [initial_capital]
    for r in daily_returns:
        equity.append(equity[-1] * (1 + r))
    
    # Total return
    total_return = (equity[-1] - initial_capital) / initial_capital * 100
    
    # Annualized return
    n_days = len(daily_returns)
    annual_return = ((1 + total_return / 100) ** (252 / n_days) - 1) * 100 if n_days > 1 else 0.0
    
    # Max drawdown
    peak = equity[0]
    max_dd = 0.0
    for eq in equity:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100
        if dd > max_dd:
            max_dd = dd
    
    # Sharpe ratio
    mean_ret = pd.Series(daily_returns).mean()
    std_ret = pd.Series(daily_returns).std()
    sharpe = (mean_ret / std_ret) * (252 ** 0.5) if std_ret > 0 else 0.0
    
    # Win rate (days with positive return)
    win_days = sum(1 for r in daily_returns if r > 0)
    win_rate = win_days / len(daily_returns) * 100
    
    return {
        'total_return': total_return,
        'annual_return': annual_return,
        'max_drawdown': max_dd,
        'sharpe_ratio': sharpe,
        'win_rate': win_rate
    }
