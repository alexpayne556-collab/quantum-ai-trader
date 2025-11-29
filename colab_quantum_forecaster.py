# ================================================================
# QUANTUM FORECASTER - COLAB COMPLETE SCRIPT
# Copy this ENTIRE file into a Colab notebook and run it
# ================================================================

# ================================================================
# STEP 1: SETUP (Run this cell first)
# ================================================================

# Uncomment these 3 lines in Colab:
# !pip install -q tensorflow numpy pandas yfinance scikit-learn
# from google.colab import drive
# drive.mount('/content/drive')

import os
import sys
import asyncio
import numpy as np
import pandas as pd
import warnings
import json
import time

warnings.filterwarnings('ignore')

# ================================================================
# FIND YOUR BACKEND FOLDER AUTOMATICALLY
# ================================================================

def find_backend_path():
    """Search for the backend folder in Google Drive."""
    possible_paths = [
        '/content/drive/MyDrive/quantum-ai-trader-v1.1/backend',
        '/content/drive/MyDrive/quantum-ai-trader/backend',
        '/content/drive/My Drive/quantum-ai-trader-v1.1/backend',
        '/content/drive/MyDrive/Quantum-AI-Trader/backend',
        '/content/drive/MyDrive/quantum_ai_trader/backend',
    ]
    
    # Check each path
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    # Search in MyDrive for any folder containing 'quantum'
    drive_root = '/content/drive/MyDrive'
    if os.path.exists(drive_root):
        for item in os.listdir(drive_root):
            if 'quantum' in item.lower():
                backend = os.path.join(drive_root, item, 'backend')
                if os.path.exists(backend):
                    return backend
    
    return None

# Try to find the path
backend_path = find_backend_path()

if backend_path is None:
    print("❌ Could not find backend folder!")
    print("\n📂 Please check your Google Drive and find the correct path.")
    print("   Then set it manually:")
    print("   backend_path = '/content/drive/MyDrive/YOUR_FOLDER_NAME/backend'")
    print("\n📂 Contents of MyDrive:")
    drive_root = '/content/drive/MyDrive'
    if os.path.exists(drive_root):
        for item in sorted(os.listdir(drive_root))[:20]:
            print(f"   • {item}")
else:
    sys.path.insert(0, backend_path)
    print(f"✅ Backend path: {backend_path}")
    print(f"✅ Path exists: {os.path.exists(backend_path)}")

# Import your modules
from quantum_orchestrator_v2 import QuantumOrchestrator
from data_cleaner import DataCleaner
from feature_engineer import FeatureEngineer
from quantum_forecaster import QuantumForecaster, ForecasterConfig
import logging
logging.basicConfig(level=logging.ERROR)

print("✅ All modules imported successfully")


# ================================================================
# STEP 2: MAIN ASYNC FUNCTION (Everything runs inside this)
# ================================================================

async def run_full_pipeline():
    """Complete pipeline: Fetch -> Engineer -> Train -> Backtest"""
    
    # ----------------------------------------------------------
    # FETCH DATA
    # ----------------------------------------------------------
    tickers = ['TSLA', 'AAPL', 'NVDA', 'MSFT', 'GOOGL']
    
    print("\n" + "="*70)
    print("STEP 1: FETCHING DATA WITH ORCHESTRATOR")
    print("="*70)
    
    data_dict = {}
    
    async with QuantumOrchestrator() as orch:
        cleaner = DataCleaner(orch)
        
        for ticker in tickers:
            print(f"\n📥 {ticker}...", end=' ', flush=True)
            try:
                df = await cleaner.clean_ticker(ticker, days=730)
                if df is None or len(df) < 400:
                    print(f"❌ Only {len(df) if df is not None else 0} bars")
                    continue
                data_dict[ticker] = df
                print(f"✓ {len(df)} bars")
            except Exception as e:
                print(f"❌ ERROR: {e}")
                continue
    
    print(f"\n✅ Fetched: {sum(len(d) for d in data_dict.values())} total bars")
    print(f"✅ Tickers: {list(data_dict.keys())}")
    
    if not data_dict:
        print("❌ No data fetched - check API keys")
        return None
    
    # ----------------------------------------------------------
    # FEATURE ENGINEERING
    # ----------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 2: FEATURE ENGINEERING")
    print("="*70)
    
    engineer = FeatureEngineer()
    
    all_X = []
    all_y_price = []
    all_y_dir = []
    all_y_vol = []
    all_y_conf = []
    
    def calc_confidence(df_price, df_vol, lookback=60):
        confidence = []
        for i in range(lookback, len(df_price)):
            returns_5 = df_price.iloc[i-5:i].pct_change().dropna()
            trend = (returns_5 > 0).mean() if len(returns_5) > 0 else 0.5
            vol_ratio = df_vol.iloc[i] / (df_vol.iloc[max(0, i-20):i].mean() + 1e-8)
            vol_signal = min(vol_ratio / 2, 1.0)
            daily_move = abs((df_price.iloc[i] - df_price.iloc[i-1]) / (df_price.iloc[i-1] + 1e-8))
            extreme = min(daily_move * 50, 1.0)
            conf = (trend * 0.4 + vol_signal * 0.3 + extreme * 0.3)
            confidence.append(np.clip(conf, 0.1, 0.95))
        return np.array([0.5] * lookback + confidence)
    
    for ticker, df in data_dict.items():
        print(f"\n📊 {ticker}...", end=' ', flush=True)
        try:
            features = engineer.engineer(df)
            X, y_price, y_dir = engineer.create_sequences(features, lookback=60)
            
            returns = df['Close'].pct_change()
            y_vol = returns.rolling(20).std().fillna(0.01).values
            y_vol = np.clip(y_vol, 0.001, 0.05)
            y_conf = calc_confidence(df['Close'], df['Volume'], lookback=60)
            
            n = len(X)
            all_X.append(X)
            all_y_price.append(y_price[:n])
            all_y_dir.append(y_dir[:n])
            all_y_vol.append(y_vol[-n:])
            all_y_conf.append(y_conf[-n:])
            
            print(f"✓ {X.shape[0]} sequences")
        except Exception as e:
            print(f"❌ ERROR: {e}")
            continue
    
    # Combine data
    X_all = np.vstack(all_X)
    y_price_all = np.concatenate(all_y_price).reshape(-1, 1).astype(np.float32)
    y_dir_all = np.concatenate(all_y_dir).reshape(-1, 1).astype(np.float32)
    y_vol_all = np.concatenate(all_y_vol).reshape(-1, 1).astype(np.float32)
    y_conf_all = np.concatenate(all_y_conf).reshape(-1, 1).astype(np.float32)
    
    print(f"\n✅ Dataset: {len(X_all)} sequences, shape {X_all.shape}")
    print(f"✅ Direction balance: {y_dir_all.mean():.1%} UP")
    
    # ----------------------------------------------------------
    # TRAIN MODEL
    # ----------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 3: TRAINING MODEL")
    print("="*70)
    
    # Split: 70% train, 15% val, 15% test
    n_train = int(0.70 * len(X_all))
    n_val = int(0.85 * len(X_all))
    
    X_train, X_val, X_test = X_all[:n_train], X_all[n_train:n_val], X_all[n_val:]
    
    y_train = {'price': y_price_all[:n_train], 'direction': y_dir_all[:n_train],
               'volatility': y_vol_all[:n_train], 'confidence': y_conf_all[:n_train]}
    y_val = {'price': y_price_all[n_train:n_val], 'direction': y_dir_all[n_train:n_val],
             'volatility': y_vol_all[n_train:n_val], 'confidence': y_conf_all[n_train:n_val]}
    y_test = {'price': y_price_all[n_val:], 'direction': y_dir_all[n_val:],
              'volatility': y_vol_all[n_val:], 'confidence': y_conf_all[n_val:]}
    
    print(f"\nTrain: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    config = ForecasterConfig(
        num_features=X_all.shape[2],
        epochs=30,
        patience=7,
        learning_rate=5e-4,
        batch_size=16
    )
    
    model = QuantumForecaster(config)
    model.compile()
    print(f"Model parameters: {model.model.count_params():,}")
    
    start_time = time.time()
    history = model.fit(X_train, y_train, X_val=X_val, y_val=y_val, epochs=30, verbose=1)
    train_time = time.time() - start_time
    
    print(f"\n✅ Training complete in {train_time:.1f}s")
    print(f"✅ Best val accuracy: {max(history.get('val_direction_accuracy', [0])):.2%}")
    
    # ----------------------------------------------------------
    # BACKTEST - THE REAL METRICS
    # ----------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 4: BACKTEST - REAL METRICS")
    print("="*70)
    
    preds = model.predict(X_test)
    pred_dir = preds['direction'].flatten()
    pred_conf = preds['confidence'].flatten()
    y_dir_test = y_test['direction'].flatten()
    
    # Simulate trades
    trades = []
    high_conf_trades = []
    equity = 100.0
    peak = 100.0
    max_drawdown = 0
    
    for i in range(len(pred_dir)):
        predicted_up = pred_dir[i] > 0.5
        actual_up = y_dir_test[i] > 0.5
        confidence = pred_conf[i]
        
        correct = predicted_up == actual_up
        pnl = 0.01 if correct else -0.01
        
        trades.append({'pnl': pnl, 'correct': correct, 'conf': confidence})
        
        equity *= (1 + pnl)
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, (peak - equity) / peak)
        
        if confidence > 0.60:
            high_conf_trades.append({'pnl': pnl, 'correct': correct})
    
    # Calculate metrics
    returns = np.array([t['pnl'] for t in trades])
    win_rate = np.mean(returns > 0)
    sharpe = (np.mean(returns) / (np.std(returns) + 1e-8)) * np.sqrt(252)
    
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    profit_factor = abs(wins.sum() / (losses.sum() + 1e-8)) if len(losses) > 0 else 99
    
    # High confidence metrics
    if high_conf_trades:
        hc_returns = np.array([t['pnl'] for t in high_conf_trades])
        hc_win_rate = np.mean(hc_returns > 0)
        hc_sharpe = (np.mean(hc_returns) / (np.std(hc_returns) + 1e-8)) * np.sqrt(252)
    else:
        hc_win_rate = 0
        hc_sharpe = 0
    
    # Print results
    print(f"\n{'='*70}")
    print(f"📊 BACKTEST RESULTS - THE REAL METRICS")
    print(f"{'='*70}")
    
    print(f"\n💰 ALL TRADES ({len(trades)}):")
    print(f"   Win Rate: {win_rate:.1%} {'✅' if win_rate >= 0.52 else '❌'}")
    print(f"   Sharpe Ratio: {sharpe:.2f} {'✅' if sharpe >= 0.5 else '⚠️' if sharpe >= 0.3 else '❌'} ← KEY METRIC")
    print(f"   Profit Factor: {profit_factor:.2f} {'✅' if profit_factor >= 1.5 else '⚠️' if profit_factor >= 1.2 else '❌'}")
    print(f"   Max Drawdown: {max_drawdown:.1%} {'✅' if max_drawdown <= 0.20 else '⚠️' if max_drawdown <= 0.30 else '❌'}")
    print(f"   Total Return: {(equity - 100):.2f}%")
    
    print(f"\n🎯 HIGH-CONFIDENCE TRADES (conf > 0.60): {len(high_conf_trades)}/{len(trades)}")
    print(f"   Win Rate: {hc_win_rate:.1%}")
    print(f"   Sharpe Ratio: {hc_sharpe:.2f}")
    
    print(f"\n📈 CONFIDENCE DISTRIBUTION:")
    print(f"   Mean: {pred_conf.mean():.2f} | Std: {pred_conf.std():.2f}")
    print(f"   Range: [{pred_conf.min():.2f}, {pred_conf.max():.2f}]")
    
    # Grade
    score = 0
    if sharpe >= 1.0: score += 2
    elif sharpe >= 0.5: score += 1
    if win_rate >= 0.55: score += 1
    if max_drawdown <= 0.20: score += 1
    if profit_factor >= 1.5: score += 1
    
    grade = "A" if score >= 4 else "B" if score >= 3 else "C" if score >= 2 else "D"
    tradeable = (sharpe >= 0.5 and win_rate >= 0.52 and max_drawdown <= 0.30)
    
    print(f"\n{'='*70}")
    print(f"GRADE: {grade} | {'✅ TRADEABLE' if tradeable else '❌ NOT READY'}")
    print(f"{'='*70}")
    
    if tradeable:
        print("\n🚀 MODEL IS READY FOR PAPER TRADING!")
    else:
        print("\n⚠️  MODEL NEEDS IMPROVEMENT:")
        if sharpe < 0.5: print("   - Sharpe too low")
        if win_rate < 0.52: print("   - Win rate too low")
        if max_drawdown > 0.30: print("   - Drawdown too high")
    
    # ----------------------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------------------
    results = {
        'sharpe_ratio': float(sharpe),
        'win_rate': float(win_rate),
        'profit_factor': float(profit_factor),
        'max_drawdown': float(max_drawdown),
        'total_return': float(equity - 100),
        'total_trades': len(trades),
        'hc_trades': len(high_conf_trades),
        'hc_sharpe': float(hc_sharpe),
        'hc_win_rate': float(hc_win_rate),
        'grade': grade,
        'tradeable': tradeable,
        'train_time': train_time
    }
    
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    for k, v in results.items():
        print(f"   {k}: {v:.4f}" if isinstance(v, float) else f"   {k}: {v}")
    
    print(f"\n{'='*70}")
    print(f"🎯 YOUR SHARPE RATIO: {sharpe:.2f}")
    print(f"💰 YOUR WIN RATE: {win_rate:.1%}")
    print(f"📉 YOUR MAX DRAWDOWN: {max_drawdown:.1%}")
    print(f"{'='*70}\n")
    
    # Save to Drive (uncomment to save)
    # os.makedirs('/content/drive/MyDrive/quantum_colab_results', exist_ok=True)
    # model.save('/content/drive/MyDrive/quantum_colab_results/quantum_forecaster.keras')
    # with open('/content/drive/MyDrive/quantum_colab_results/results.json', 'w') as f:
    #     json.dump(results, f, indent=2)
    # print("✅ Saved to Google Drive")
    
    return results


# ================================================================
# STEP 3: RUN THE PIPELINE
# ================================================================

# In Colab, just use await directly:
results = asyncio.run(run_full_pipeline())
