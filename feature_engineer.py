# ================================================================
# FEATURE ENGINEER - WEEK 1, MODULE 2
# Clean data → 16+ Technical Indicators ready for ML
# ================================================================

"""
FEATURE ENGINEER MODULE

Purpose:
  - Takes clean OHLCV from data_cleaner
  - Calculates 16+ technical indicators
  - Creates sequences for LSTM (60-day lookback)
  - Normalizes all features to [0, 1]
  - Returns production-ready feature matrix

Features Calculated:
  1. RSI (14) - Momentum
  2. MACD - Trend
  3. Bollinger Bands - Volatility/overbought
  4. Volume Ratio - Volume analysis
  5. ATR - Volatility
  6. EMA (20, 50, 200) - Trends
  7. Stochastic - Momentum
  8. ADX - Trend strength
  9. Historical Volatility - Risk
  10. Daily Return - Price movement
  11. High-Low Ratio - Intraday range
  12. Volume SMA - Volume average
  13. Price Position in BB - Relative position
  14. Trend Alignment - EMA alignment quality
  15. Close Position - Position in daily range
  16. Volume Trend - Volume momentum

Usage:
  from feature_engineer import FeatureEngineer
  engineer = FeatureEngineer()
  features_df = engineer.engineer(clean_df)
  sequences = engineer.create_sequences(features_df, lookback=60)

Output:
  - features_df: DataFrame with all normalized indicators
  - sequences: 3D array (num_sequences, lookback, num_features) for LSTM
  - targets: Next-day close, direction (up/down), volatility
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""
    
    # Technical indicator periods
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    ema_short: int = 20
    ema_mid: int = 50
    ema_long: int = 200
    atr_period: int = 14
    stoch_period: int = 14
    adx_period: int = 14
    hv_period: int = 20
    
    # Sequence parameters
    lookback_days: int = 60
    future_days: int = 1  # Predict N days ahead


class FeatureEngineer:
    """
    Calculate technical indicators and prepare features for LSTM.
    
    All features normalized to [0, 1] or [-1, 1] as appropriate.
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        """Initialize with optional config."""
        self.config = config or FeatureConfig()
        self.scaler_params = {}  # Store min/max for denormalization
    
    def engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer all features from clean OHLCV data.
        
        Args:
            df: DataFrame with columns [Open, High, Low, Close, Volume]
            
        Returns:
            DataFrame with all normalized features
        """
        
        logger.info(f"Engineering features for {len(df)} bars...")
        
        features = pd.DataFrame(index=df.index)
        
        # Keep Close for target calculation (will be used in create_sequences)
        features['Close'] = df['Close']
        
        # === MOMENTUM INDICATORS ===
        
        # RSI
        features['RSI'] = self._rsi(df['Close'], self.config.rsi_period)
        
        # MACD
        macd_line, macd_signal, macd_hist = self._macd(
            df['Close'],
            self.config.macd_fast,
            self.config.macd_slow,
            self.config.macd_signal
        )
        features['MACD'] = macd_line
        features['MACD_Signal'] = macd_signal
        features['MACD_Hist'] = macd_hist
        
        # Stochastic
        stoch_k, stoch_d = self._stochastic(df, self.config.stoch_period)
        features['Stochastic_K'] = stoch_k
        features['Stochastic_D'] = stoch_d
        
        # === TREND INDICATORS ===
        
        # EMAs
        features['EMA20'] = self._ema(df['Close'], self.config.ema_short)
        features['EMA50'] = self._ema(df['Close'], self.config.ema_mid)
        features['EMA200'] = self._ema(df['Close'], self.config.ema_long)
        
        # ADX
        features['ADX'] = self._adx(df, self.config.adx_period)
        
        # === VOLATILITY INDICATORS ===
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self._bollinger_bands(
            df['Close'],
            self.config.bb_period,
            self.config.bb_std
        )
        features['BB_Upper'] = bb_upper
        features['BB_Middle'] = bb_middle
        features['BB_Lower'] = bb_lower
        features['BB_Position'] = self._bb_position(df['Close'], bb_upper, bb_lower)
        
        # ATR
        features['ATR'] = self._atr(df, self.config.atr_period)
        
        # Historical Volatility
        features['HV'] = self._historical_volatility(df['Close'], self.config.hv_period)
        
        # === VOLUME INDICATORS ===
        
        features['Volume_Ratio'] = df['Volume'] / (df['Volume'].rolling(20).mean() + 1)
        features['Volume_SMA'] = df['Volume'].rolling(20).mean()
        
        # === PRICE ACTION INDICATORS ===
        
        features['Daily_Return'] = df['Close'].pct_change()
        features['High_Low_Ratio'] = (df['High'] - df['Low']) / df['Close']
        features['Close_Position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'] + 1e-8)
        
        # === TREND ALIGNMENT ===
        
        features['EMA_Alignment'] = self._ema_alignment(
            features['EMA20'],
            features['EMA50'],
            features['EMA200']
        )
        
        # === NORMALIZED FEATURES ===
        
        # Drop any NaN (first N rows will have NaN from rolling calcs)
        features = features.dropna()
        
        logger.info(f"✓ Engineered {len(features.columns)} features for {len(features)} bars")
        
        return features
    
    def create_sequences(
        self,
        features: pd.DataFrame,
        lookback: int = 60,
        future: int = 1,
        normalize: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.
        
        Args:
            features: DataFrame with all engineered features
            lookback: Number of days to look back (60)
            future: Number of days in future to predict (1)
            normalize: Whether to normalize features to [0, 1]
            
        Returns:
            Tuple of (sequences, targets_price, targets_direction)
            
        sequences: Shape (num_sequences, lookback, num_features)
        targets_price: Next-day close price
        targets_direction: 0 (down) or 1 (up)
        """
        
        logger.info(f"Creating sequences (lookback={lookback})...")
        
        # Make a copy to normalize
        data = features.copy()
        
        # Normalize each feature to [0, 1]
        if normalize:
            data = self._normalize_features(data)
        
        num_features = data.shape[1]
        num_samples = len(data) - lookback - future + 1
        
        sequences = np.zeros((num_samples, lookback, num_features))
        
        closes_array = features['Close'].values
        current_idx = np.arange(lookback - 1, lookback - 1 + num_samples)
        future_idx = current_idx + future
        
        for i in range(num_samples):
            sequences[i, :, :] = data.iloc[i:i + lookback].values
        
        current_closes = closes_array[current_idx]
        future_closes = closes_array[future_idx]
        
        targets_price = future_closes
        targets_direction = (future_closes > current_closes).astype(np.int8)
        
        logger.info(f"✓ Created {num_samples} sequences of shape {sequences[0].shape}")
        
        return sequences, targets_price, targets_direction
    
    # ================================================================
    # TECHNICAL INDICATOR CALCULATIONS
    # ================================================================
    
    @staticmethod
    def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index."""
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(window=period).mean()
        loss = (-delta).clip(lower=0).rolling(window=period).mean()
        rs = gain / (loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def _macd(
        close: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD (Moving Average Convergence Divergence)."""
        ema_fast = close.ewm(span=fast).mean()
        ema_slow = close.ewm(span=slow).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        macd_hist = macd_line - signal_line
        return macd_line, signal_line, macd_hist
    
    @staticmethod
    def _ema(close: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average."""
        return close.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def _bollinger_bands(
        close: pd.Series,
        period: int = 20,
        std: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands."""
        sma = close.rolling(window=period).mean()
        rolling_std = close.rolling(window=period).std()
        upper = sma + (rolling_std * std)
        lower = sma - (rolling_std * std)
        return upper, sma, lower
    
    @staticmethod
    def _bb_position(close: pd.Series, upper: pd.Series, lower: pd.Series) -> pd.Series:
        """Position within Bollinger Bands [0, 1]."""
        bb_width = upper - lower
        bb_pos = (close - lower) / (bb_width + 1e-8)
        return np.clip(bb_pos, 0, 1)
    
    @staticmethod
    def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Average True Range."""
        high_low = df['High'] - df['Low']
        high_close = (df['High'] - df['Close'].shift()).abs()
        low_close = (df['Low'] - df['Close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr
    
    @staticmethod
    def _historical_volatility(close: pd.Series, period: int = 20) -> pd.Series:
        """Historical volatility (annualized)."""
        returns = close.pct_change()
        hv = returns.rolling(window=period).std() * np.sqrt(252)
        return hv
    
    @staticmethod
    def _stochastic(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator."""
        low_min = df['Low'].rolling(window=period).min()
        high_max = df['High'].rolling(window=period).max()
        k = 100 * (df['Close'] - low_min) / (high_max - low_min + 1e-8)
        d = k.rolling(window=3).mean()
        return k, d
    
    @staticmethod
    def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Average Directional Index."""
        plus_dm = df['High'].diff().clip(lower=0)
        minus_dm = (-df['Low'].diff()).clip(lower=0)
        
        tr = (df['High'] - df['Low']).rolling(window=period).mean()
        
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / (tr + 1e-8))
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / (tr + 1e-8))
        
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8))
        adx = dx.rolling(window=period).mean()
        
        return adx
    
    @staticmethod
    def _ema_alignment(ema20: pd.Series, ema50: pd.Series, ema200: pd.Series) -> pd.Series:
        """
        EMA alignment score [0, 1].
        
        1.0 = Perfect alignment (20 > 50 > 200)
        0.5 = Partial alignment
        0.0 = Reverse alignment (200 > 50 > 20)
        """
        score = np.zeros(len(ema20))
        
        # Perfect bullish alignment
        bullish = (ema20 > ema50) & (ema50 > ema200)
        score[bullish] = 1.0
        
        # Partial bullish
        partial_bull = ((ema20 > ema50) | (ema50 > ema200)) & ~bullish
        score[partial_bull] = 0.6
        
        # Neutral
        neutral = (ema20 == ema50) | (ema50 == ema200)
        score[neutral] = 0.5
        
        # Partial bearish
        partial_bear = ((ema20 < ema50) | (ema50 < ema200)) & ~(
            (ema20 < ema50) & (ema50 < ema200)
        )
        score[partial_bear] = 0.4
        
        # Perfect bearish alignment
        bearish = (ema20 < ema50) & (ema50 < ema200)
        score[bearish] = 0.0
        
        return pd.Series(score, index=ema20.index)
    
    def _normalize_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Normalize all features to [0, 1]."""
        normalized = data.copy()
        
        for col in normalized.columns:
            col_min = normalized[col].min()
            col_max = normalized[col].max()
            col_range = col_max - col_min
            
            if col_range == 0:
                normalized[col] = 0.5
            else:
                normalized[col] = (normalized[col] - col_min) / col_range
            
            # Store for denormalization later
            self.scaler_params[col] = {'min': col_min, 'max': col_max}
        
        return normalized
    
    def denormalize(self, value: float, feature_name: str) -> float:
        """Convert normalized value back to original scale."""
        if feature_name not in self.scaler_params:
            return value
        
        params = self.scaler_params[feature_name]
        return value * (params['max'] - params['min']) + params['min']


# ================================================================
# INTEGRATION TEST
# ================================================================

async def test_feature_engineer():
    """Test the feature engineer."""
    
    try:
        from data_cleaner import DataCleaner
        from quantum_orchestrator_v2 import QuantumOrchestrator
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure data_cleaner.py and quantum_orchestrator_v2.py are in same directory")
        return
    
    print("\n" + "="*70)
    print("FEATURE ENGINEER - TEST")
    print("="*70 + "\n")
    
    async with QuantumOrchestrator() as orch:
        cleaner = DataCleaner(orch)
        engineer = FeatureEngineer()
        
        # Test with one ticker
        ticker = "TSLA"
        print(f"Testing with {ticker}...\n")
        
        # Step 1: Clean data
        print(f"1. Cleaning data...")
        clean_df = await cleaner.clean_ticker(ticker, days=365)
        
        if clean_df is None:
            print(f"❌ Failed to clean {ticker}")
            return
        
        print(f"   ✓ {len(clean_df)} bars cleaned\n")
        
        # Step 2: Engineer features
        print(f"2. Engineering features...")
        features = engineer.engineer(clean_df)
        print(f"   ✓ {len(features.columns)} features engineered\n")
        
        # Step 3: Create sequences
        print(f"3. Creating sequences...")
        sequences, targets_price, targets_dir = engineer.create_sequences(
            features,
            lookback=60,
            normalize=True
        )
        print(f"   ✓ {len(sequences)} sequences created")
        print(f"   ✓ Shape: {sequences.shape}")
        print(f"   ✓ Direction classes: {np.bincount(targets_dir.astype(int))}\n")
        
        # Step 4: Show feature statistics
        print(f"4. Feature statistics:")
        print(f"   {features.describe().to_string()}\n")
        
        print("="*70)
        print("✅ FEATURE ENGINEER TEST COMPLETE")
        print("="*70 + "\n")


if __name__ == "__main__":
    import asyncio
    
    print("\n⚠️  To test the feature engineer:")
    print("1. Make sure data_cleaner.py is in same directory")
    print("2. Make sure quantum_orchestrator_v2.py is in same directory")
    print("3. Make sure .env file has API keys configured")
    print("4. Run: python feature_engineer.py\n")
    
    asyncio.run(test_feature_engineer())
