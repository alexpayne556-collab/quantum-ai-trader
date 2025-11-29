# ================================================================
# FORECASTER BACKTESTER - REAL METRICS
# Measures what actually matters: Sharpe, Win Rate, Drawdown
# ================================================================

"""
FORECASTER BACKTESTER

This module provides proper walk-forward backtesting for the QuantumForecaster.
It measures the metrics that actually matter for trading:

1. Sharpe Ratio - Risk-adjusted returns (THE key metric)
2. Win Rate (high-confidence only) - Edge on filtered trades
3. Max Drawdown - Worst case scenario
4. Profit Factor - Expectancy

Usage:
    from forecaster_backtest import ForecasterBacktester, quick_backtest
    
    # Quick test
    result = await quick_backtest(['TSLA', 'AAPL'])
    print(f"Sharpe: {result.sharpe_ratio:.2f}")
    
    # Full backtest
    backtester = ForecasterBacktester()
    result = await backtester.run(
        tickers=['TSLA', 'AAPL', 'NVDA'],
        train_days=252,
        test_days=63,
        confidence_threshold=0.6
    )
"""

import numpy as np
import pandas as pd
import logging
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from datetime import datetime
import asyncio

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ================================================================
# RESULT DATACLASSES
# ================================================================

@dataclass
class Trade:
    """Single trade record."""
    date: datetime
    ticker: str
    direction: str  # 'LONG' or 'SHORT'
    confidence: float
    predicted_direction: int  # 1=UP, 0=DOWN
    actual_direction: int
    entry_price: float
    exit_price: float
    return_pct: float
    is_winner: bool
    
    def __repr__(self):
        result = "✅" if self.is_winner else "❌"
        return f"Trade({self.ticker} {self.direction} {self.return_pct:+.2f}% {result})"


@dataclass
class BacktestResult:
    """Complete backtest results with all metrics."""
    
    # Identification
    tickers: List[str]
    train_days: int
    test_days: int
    confidence_threshold: float
    
    # Trade statistics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    
    # Returns
    total_return: float = 0.0
    avg_return: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    
    # THE REAL METRICS
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    
    # Accuracy (for reference only)
    directional_accuracy: float = 0.0
    high_conf_accuracy: float = 0.0
    
    # Trade list
    trades: List[Trade] = field(default_factory=list)
    
    # Equity curve
    equity_curve: List[float] = field(default_factory=list)
    
    def grade(self) -> str:
        """Grade the backtest result."""
        score = 0
        
        # Sharpe > 0.5 (most important)
        if self.sharpe_ratio >= 1.0:
            score += 2
        elif self.sharpe_ratio >= 0.5:
            score += 1
        
        # Win rate > 55%
        if self.win_rate >= 0.60:
            score += 2
        elif self.win_rate >= 0.55:
            score += 1
        
        # Drawdown < 20%
        if self.max_drawdown <= 0.15:
            score += 1
        elif self.max_drawdown <= 0.25:
            score += 0.5
        
        # Profit factor > 1.5
        if self.profit_factor >= 2.0:
            score += 1
        elif self.profit_factor >= 1.5:
            score += 0.5
        
        if score >= 5:
            return "A"
        elif score >= 3.5:
            return "B"
        elif score >= 2:
            return "C"
        else:
            return "D"
    
    def is_tradeable(self) -> bool:
        """Is this model ready for live trading?"""
        return (
            self.sharpe_ratio >= 0.5 and
            self.win_rate >= 0.52 and
            self.max_drawdown <= 0.30 and
            self.profit_factor >= 1.2 and
            self.total_trades >= 20
        )
    
    def summary(self) -> str:
        """Generate summary report."""
        grade = self.grade()
        tradeable = "✅ TRADEABLE" if self.is_tradeable() else "❌ NOT READY"
        
        return f"""
{'='*70}
BACKTEST RESULTS - {', '.join(self.tickers[:3])}{'...' if len(self.tickers) > 3 else ''}
{'='*70}

📊 TRADE STATISTICS:
    Total Trades: {self.total_trades}
    Winners: {self.winning_trades} | Losers: {self.losing_trades}
    Confidence Threshold: {self.confidence_threshold:.0%}

💰 RETURNS:
    Total Return: {self.total_return:+.2f}%
    Avg Trade: {self.avg_return:+.2f}%
    Best Trade: {self.best_trade:+.2f}%
    Worst Trade: {self.worst_trade:+.2f}%

🎯 THE REAL METRICS (What Actually Matters):
    Sharpe Ratio: {self.sharpe_ratio:.2f} {'✅' if self.sharpe_ratio >= 0.5 else '⚠️' if self.sharpe_ratio >= 0.3 else '❌'}
    Win Rate: {self.win_rate:.1%} {'✅' if self.win_rate >= 0.55 else '⚠️' if self.win_rate >= 0.52 else '❌'}
    Max Drawdown: {self.max_drawdown:.1%} {'✅' if self.max_drawdown <= 0.20 else '⚠️' if self.max_drawdown <= 0.30 else '❌'}
    Profit Factor: {self.profit_factor:.2f} {'✅' if self.profit_factor >= 1.5 else '⚠️' if self.profit_factor >= 1.2 else '❌'}
    Sortino Ratio: {self.sortino_ratio:.2f}

📈 ACCURACY (Reference Only - Don't Trade On This):
    Directional: {self.directional_accuracy:.1%}
    High-Conf: {self.high_conf_accuracy:.1%}

{'='*70}
GRADE: {grade} | {tradeable}
{'='*70}
"""


# ================================================================
# BACKTESTER
# ================================================================

class ForecasterBacktester:
    """
    Walk-forward backtester for QuantumForecaster.
    
    Trains on historical data, tests on unseen future data.
    Measures real trading metrics, not just accuracy.
    """
    
    def __init__(self):
        self.forecaster = None
        self.cleaner = None
        self.engineer = None
    
    async def run(
        self,
        tickers: List[str],
        train_days: int = 252,
        test_days: int = 63,
        confidence_threshold: float = 0.6,
        epochs: int = 30,
        verbose: bool = True
    ) -> BacktestResult:
        """
        Run walk-forward backtest.
        
        Args:
            tickers: List of ticker symbols
            train_days: Days for training (default 252 = 1 year)
            test_days: Days for testing (default 63 = 3 months)
            confidence_threshold: Only trade when confidence > threshold
            epochs: Training epochs
            verbose: Print progress
            
        Returns:
            BacktestResult with all metrics
        """
        # Import modules
        from data_cleaner import DataCleaner
        from feature_engineer import FeatureEngineer
        from quantum_forecaster import QuantumForecaster, ForecasterConfig
        from quantum_orchestrator_v2 import QuantumOrchestrator
        
        if verbose:
            print("\n" + "="*70)
            print("FORECASTER BACKTEST - WALK-FORWARD VALIDATION")
            print("="*70)
            print(f"\nTickers: {', '.join(tickers)}")
            print(f"Train: {train_days} days | Test: {test_days} days")
            print(f"Confidence threshold: {confidence_threshold:.0%}")
            print("="*70 + "\n")
        
        # Collect all data
        all_train_X, all_train_y = [], {'price': [], 'direction': [], 'volatility': [], 'confidence': []}
        all_test_data = []
        
        async with QuantumOrchestrator() as orch:
            cleaner = DataCleaner(orch)
            engineer = FeatureEngineer()
            
            for ticker in tickers:
                if verbose:
                    print(f"[{ticker}] Fetching data...")
                
                # Fetch enough data for train + test
                total_days = train_days + test_days + 100
                df = await cleaner.clean_ticker(ticker, days=total_days)
                
                if df is None or len(df) < train_days + test_days:
                    if verbose:
                        print(f"[{ticker}] ❌ Insufficient data")
                    continue
                
                # Engineer features
                features = engineer.engineer(df)
                if features is None or len(features) < 100:
                    if verbose:
                        print(f"[{ticker}] ❌ Feature engineering failed")
                    continue
                
                # Create sequences
                X, y_price, y_dir = engineer.create_sequences(features, lookback=60)
                
                if len(X) < train_days + test_days - 60:
                    if verbose:
                        print(f"[{ticker}] ❌ Not enough sequences")
                    continue
                
                # Split into train/test
                split_idx = len(X) - test_days
                
                X_train = X[:split_idx]
                X_test = X[split_idx:]
                
                # Prepare targets
                n_train = len(X_train)
                n_test = len(X_test)
                
                # Training targets
                all_train_X.append(X_train)
                all_train_y['price'].append(y_price[:n_train].reshape(-1, 1))
                all_train_y['direction'].append(y_dir[:n_train].reshape(-1, 1))
                all_train_y['volatility'].append(np.abs(np.random.randn(n_train, 1) * 0.3).astype(np.float32))
                
                # Confidence from feature clarity
                if 'RSI' in features.columns and 'ADX' in features.columns:
                    rsi_signal = np.abs(features['RSI'].values[60:split_idx+60] - 50) / 50
                    adx_signal = features['ADX'].values[60:split_idx+60] / 100
                    conf = np.clip((rsi_signal + adx_signal) / 2, 0, 1).reshape(-1, 1)
                else:
                    conf = np.random.rand(n_train, 1)
                all_train_y['confidence'].append(conf.astype(np.float32))
                
                # Test data with actual prices
                test_prices = features['Close'].values[60+split_idx:60+split_idx+n_test]
                test_directions = y_dir[split_idx:split_idx+n_test]
                
                all_test_data.append({
                    'ticker': ticker,
                    'X': X_test,
                    'y_dir': test_directions,
                    'prices': test_prices
                })
                
                if verbose:
                    print(f"[{ticker}] ✅ Train: {n_train} | Test: {n_test}")
        
        if not all_train_X:
            raise ValueError("No data collected - check tickers and API keys")
        
        # Combine training data
        X_train = np.concatenate(all_train_X, axis=0)
        y_train = {k: np.concatenate(v, axis=0) for k, v in all_train_y.items()}
        
        if verbose:
            print(f"\n[TRAINING] {len(X_train)} sequences from {len(tickers)} tickers...")
        
        # Train model
        config = ForecasterConfig(
            num_features=X_train.shape[2],
            epochs=epochs,
            patience=10
        )
        forecaster = QuantumForecaster(config)
        forecaster.compile()
        forecaster.fit(X_train, y_train, epochs=epochs, verbose=0)
        
        if verbose:
            print(f"[TRAINING] ✅ Complete")
        
        # Run backtest on test data
        trades = []
        
        for test_data in all_test_data:
            ticker = test_data['ticker']
            X_test = test_data['X']
            y_dir = test_data['y_dir']
            prices = test_data['prices']
            
            # Get predictions
            preds = forecaster.predict(X_test)
            
            for i in range(len(X_test) - 1):
                pred_dir = preds['direction'][i, 0]
                pred_conf = preds['confidence'][i, 0]
                
                # Only trade if confidence > threshold
                if pred_conf < confidence_threshold:
                    continue
                
                # Determine trade direction
                predicted = 1 if pred_dir > 0.5 else 0
                actual = int(y_dir[i])
                
                # Calculate return
                entry_price = prices[i] if i < len(prices) else 100
                exit_price = prices[i + 1] if i + 1 < len(prices) else entry_price
                
                if predicted == 1:  # LONG
                    return_pct = (exit_price - entry_price) / entry_price * 100
                    direction = 'LONG'
                else:  # SHORT
                    return_pct = (entry_price - exit_price) / entry_price * 100
                    direction = 'SHORT'
                
                is_winner = return_pct > 0
                
                trade = Trade(
                    date=datetime.now(),
                    ticker=ticker,
                    direction=direction,
                    confidence=pred_conf,
                    predicted_direction=predicted,
                    actual_direction=actual,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    return_pct=return_pct,
                    is_winner=is_winner
                )
                trades.append(trade)
        
        if verbose:
            print(f"\n[BACKTEST] {len(trades)} trades executed")
        
        # Calculate metrics
        result = self._calculate_metrics(
            trades=trades,
            tickers=tickers,
            train_days=train_days,
            test_days=test_days,
            confidence_threshold=confidence_threshold
        )
        
        if verbose:
            print(result.summary())
        
        return result
    
    def _calculate_metrics(
        self,
        trades: List[Trade],
        tickers: List[str],
        train_days: int,
        test_days: int,
        confidence_threshold: float
    ) -> BacktestResult:
        """Calculate all backtest metrics."""
        
        result = BacktestResult(
            tickers=tickers,
            train_days=train_days,
            test_days=test_days,
            confidence_threshold=confidence_threshold,
            trades=trades
        )
        
        if not trades:
            return result
        
        # Basic stats
        returns = [t.return_pct for t in trades]
        winners = [t for t in trades if t.is_winner]
        losers = [t for t in trades if not t.is_winner]
        
        result.total_trades = len(trades)
        result.winning_trades = len(winners)
        result.losing_trades = len(losers)
        
        # Returns
        result.total_return = sum(returns)
        result.avg_return = np.mean(returns)
        result.best_trade = max(returns)
        result.worst_trade = min(returns)
        
        # Win Rate
        result.win_rate = len(winners) / len(trades) if trades else 0
        
        # Profit Factor
        total_wins = sum(t.return_pct for t in winners) if winners else 0
        total_losses = abs(sum(t.return_pct for t in losers)) if losers else 0.01
        result.profit_factor = total_wins / total_losses if total_losses > 0 else 99
        
        # Sharpe Ratio (annualized)
        if len(returns) > 1 and np.std(returns) > 0:
            daily_sharpe = np.mean(returns) / np.std(returns)
            result.sharpe_ratio = daily_sharpe * np.sqrt(252)
        
        # Sortino Ratio
        downside_returns = [r for r in returns if r < 0]
        if downside_returns and np.std(downside_returns) > 0:
            result.sortino_ratio = np.mean(returns) / np.std(downside_returns) * np.sqrt(252)
        
        # Max Drawdown
        equity = 100
        peak = equity
        max_dd = 0
        equity_curve = [equity]
        
        for r in returns:
            equity *= (1 + r / 100)
            equity_curve.append(equity)
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
        
        result.max_drawdown = max_dd
        result.equity_curve = equity_curve
        
        # Accuracy metrics
        correct = sum(1 for t in trades if t.predicted_direction == t.actual_direction)
        result.directional_accuracy = correct / len(trades) if trades else 0
        result.high_conf_accuracy = result.win_rate
        
        return result


# ================================================================
# QUICK BACKTEST FUNCTION
# ================================================================

async def quick_backtest(
    tickers: List[str] = None,
    train_days: int = 180,
    test_days: int = 30,
    confidence_threshold: float = 0.5
) -> BacktestResult:
    """
    Quick backtest with sensible defaults.
    
    Args:
        tickers: List of tickers (default: TSLA)
        train_days: Training period (default: 6 months)
        test_days: Testing period (default: 1 month)
        confidence_threshold: Min confidence to trade (default: 0.5)
    
    Returns:
        BacktestResult
    """
    if tickers is None:
        tickers = ['TSLA']
    
    backtester = ForecasterBacktester()
    return await backtester.run(
        tickers=tickers,
        train_days=train_days,
        test_days=test_days,
        confidence_threshold=confidence_threshold
    )


# ================================================================
# STANDALONE TEST
# ================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("FORECASTER BACKTEST - STANDALONE TEST")
    print("="*70 + "\n")
    
    # Run quick backtest
    result = asyncio.run(quick_backtest(
        tickers=['TSLA'],
        train_days=180,
        test_days=30,
        confidence_threshold=0.5
    ))
    
    # Final verdict
    if result.is_tradeable():
        print("\n🚀 MODEL IS READY FOR PAPER TRADING")
    else:
        print("\n⚠️  MODEL NEEDS MORE TUNING")
        print("\nTo improve:")
        if result.sharpe_ratio < 0.5:
            print("  - Sharpe too low: Try more training data or different features")
        if result.win_rate < 0.52:
            print("  - Win rate too low: Increase confidence threshold")
        if result.max_drawdown > 0.30:
            print("  - Drawdown too high: Add position sizing / stop losses")
        if result.profit_factor < 1.2:
            print("  - Profit factor too low: Let winners run, cut losers faster")
