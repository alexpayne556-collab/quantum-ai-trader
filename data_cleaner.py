# ================================================================
# DATA CLEANER - WEEK 1, MODULE 1
# Raw API data → Clean normalized OHLCV ready for ML
# ================================================================

"""
DATA CLEANER MODULE

Purpose:
  - Takes raw data from QuantumOrchestrator (multiple API sources)
  - Validates OHLCV structure and data quality
  - Handles missing values (forward fill, interpolation)
  - Removes outliers (>5 std from rolling mean)
  - Normalizes column names to standard format
  - Returns clean DataFrame ready for feature engineering

Usage:
  from data_cleaner import DataCleaner
  from quantum_orchestrator_v2 import QuantumOrchestrator
  
  async with QuantumOrchestrator() as orch:
      cleaner = DataCleaner(orch)
      clean_df = await cleaner.clean_ticker('TSLA', days=365)

Output:
  - DataFrame with columns: [Open, High, Low, Close, Volume]
  - DatetimeIndex (sorted ascending)
  - No NaN values
  - No extreme outliers
  - Ready for feature engineering
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CleaningConfig:
    """Configuration for data cleaning operations."""
    
    # Missing value handling
    max_missing_pct: float = 0.10  # Max 10% missing values allowed
    ffill_limit: int = 5  # Max consecutive forward fills
    
    # Outlier detection
    outlier_std_threshold: float = 5.0  # Remove values > 5 std from rolling mean
    outlier_window: int = 20  # Rolling window for outlier detection
    
    # Data validation
    min_bars: int = 30  # Minimum bars required
    min_volume: int = 1000  # Minimum average volume
    
    # Price validation
    max_daily_change_pct: float = 50.0  # Flag if daily change > 50%


@dataclass
class CleaningReport:
    """Report of cleaning operations performed."""
    ticker: str
    original_rows: int
    final_rows: int
    missing_filled: int
    outliers_removed: int
    date_range: Tuple[datetime, datetime]
    success: bool
    errors: List[str]
    
    def __str__(self):
        return (
            f"CleaningReport({self.ticker}): "
            f"{self.original_rows}→{self.final_rows} rows, "
            f"{self.missing_filled} filled, {self.outliers_removed} outliers removed"
        )


class DataCleaner:
    """
    Clean and validate market data from multiple API sources.
    
    Handles:
    - Column name normalization (different APIs use different names)
    - Missing value imputation (forward fill + interpolation)
    - Outlier detection and removal
    - Data validation (min bars, volume, price sanity)
    """
    
    # Standard column mapping from various API formats
    COLUMN_MAPPINGS = {
        # Lowercase variants
        'open': 'Open', 'high': 'High', 'low': 'Low', 
        'close': 'Close', 'volume': 'Volume',
        # Adjusted variants
        'adj close': 'Close', 'adj_close': 'Close', 'adjclose': 'Close',
        'adjusted_close': 'Close',
        # Other variants
        'o': 'Open', 'h': 'High', 'l': 'Low', 'c': 'Close', 'v': 'Volume',
    }
    
    REQUIRED_COLUMNS = ['Open', 'High', 'Low', 'Close', 'Volume']
    
    def __init__(self, orchestrator=None, config: Optional[CleaningConfig] = None):
        """
        Initialize the data cleaner.
        
        Args:
            orchestrator: QuantumOrchestrator instance for fetching data.
                         If None, cleaner only processes provided DataFrames.
            config: Optional cleaning configuration.
        """
        self.orchestrator = orchestrator
        self.config = config or CleaningConfig()
        self.reports: Dict[str, CleaningReport] = {}
    
    async def clean_ticker(
        self,
        ticker: str,
        days: int = 365,
        df: Optional[pd.DataFrame] = None
    ) -> Optional[pd.DataFrame]:
        """
        Fetch and clean data for a single ticker.
        
        Args:
            ticker: Stock ticker symbol
            days: Number of days of history to fetch
            df: Optional pre-fetched DataFrame (skips orchestrator fetch)
            
        Returns:
            Cleaned DataFrame or None if cleaning failed
        """
        errors = []
        
        # Step 1: Fetch data if not provided
        if df is None:
            if self.orchestrator is None:
                logger.error(f"No orchestrator and no DataFrame provided for {ticker}")
                return None
            
            logger.info(f"Fetching {ticker} ({days} days)...")
            result = await self.orchestrator.fetch_with_fallback(ticker, days)
            
            if not result.success or result.data is None:
                logger.error(f"Failed to fetch {ticker}: {result.error}")
                return None
            
            df = result.data.copy()
            logger.info(f"✓ Fetched {len(df)} bars from {result.source}")
        
        original_rows = len(df)
        
        # Step 2: Normalize column names
        df = self._normalize_columns(df)
        
        if not self._validate_columns(df):
            errors.append("Missing required columns after normalization")
            self._save_report(ticker, original_rows, 0, 0, 0, None, False, errors)
            return None
        
        # Step 3: Ensure datetime index
        df = self._ensure_datetime_index(df)
        
        # Step 4: Sort by date ascending
        df = df.sort_index()
        
        # Step 5: Convert to numeric
        df = self._convert_to_numeric(df)
        
        # Step 6: Handle missing values
        missing_before = df.isnull().sum().sum()
        df = self._handle_missing_values(df)
        missing_filled = missing_before - df.isnull().sum().sum()
        
        # Step 7: Remove outliers
        rows_before_outliers = len(df)
        df = self._remove_outliers(df)
        outliers_removed = rows_before_outliers - len(df)
        
        # Step 8: Final validation
        if not self._validate_data(df, errors):
            self._save_report(ticker, original_rows, len(df), missing_filled, 
                            outliers_removed, None, False, errors)
            return None
        
        # Step 9: Select only required columns
        df = df[self.REQUIRED_COLUMNS].copy()
        
        # Save report
        date_range = (df.index.min(), df.index.max())
        self._save_report(ticker, original_rows, len(df), missing_filled,
                         outliers_removed, date_range, True, errors)
        
        logger.info(f"✓ {ticker}: {len(df)} bars, "
                   f"date range {date_range[0].strftime('%Y-%m-%d')} to {date_range[1].strftime('%Y-%m-%d')}")
        
        return df
    
    async def clean_multiple(
        self,
        tickers: List[str],
        days: int = 365
    ) -> Dict[str, pd.DataFrame]:
        """
        Clean data for multiple tickers.
        
        Args:
            tickers: List of ticker symbols
            days: Number of days of history
            
        Returns:
            Dictionary mapping ticker to cleaned DataFrame
        """
        results = {}
        
        for ticker in tickers:
            df = await self.clean_ticker(ticker, days)
            if df is not None:
                results[ticker] = df
        
        logger.info(f"✓ Cleaned {len(results)}/{len(tickers)} tickers")
        return results
    
    def clean_dataframe(self, df: pd.DataFrame, ticker: str = "UNKNOWN") -> Optional[pd.DataFrame]:
        """
        Clean a pre-fetched DataFrame (synchronous version).
        
        Args:
            df: DataFrame with OHLCV data
            ticker: Ticker symbol for reporting
            
        Returns:
            Cleaned DataFrame or None if cleaning failed
        """
        import asyncio
        
        # Create a simple async wrapper
        async def _clean():
            return await self.clean_ticker(ticker, df=df)
        
        # Run in event loop
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If already in async context, create task
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, _clean())
                    return future.result()
            else:
                return loop.run_until_complete(_clean())
        except RuntimeError:
            return asyncio.run(_clean())
    
    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to standard format."""
        df = df.copy()
        
        # Build rename mapping
        rename_map = {}
        for col in df.columns:
            col_lower = str(col).lower().strip()
            if col_lower in self.COLUMN_MAPPINGS:
                rename_map[col] = self.COLUMN_MAPPINGS[col_lower]
            elif col_lower.replace(' ', '_') in self.COLUMN_MAPPINGS:
                rename_map[col] = self.COLUMN_MAPPINGS[col_lower.replace(' ', '_')]
        
        df.rename(columns=rename_map, inplace=True)
        
        # Handle case where column is already correct but different case
        for col in df.columns:
            if col.lower() == 'open' and col != 'Open':
                df.rename(columns={col: 'Open'}, inplace=True)
            elif col.lower() == 'high' and col != 'High':
                df.rename(columns={col: 'High'}, inplace=True)
            elif col.lower() == 'low' and col != 'Low':
                df.rename(columns={col: 'Low'}, inplace=True)
            elif col.lower() == 'close' and col != 'Close':
                df.rename(columns={col: 'Close'}, inplace=True)
            elif col.lower() == 'volume' and col != 'Volume':
                df.rename(columns={col: 'Volume'}, inplace=True)
        
        return df
    
    def _validate_columns(self, df: pd.DataFrame) -> bool:
        """Check if all required columns are present."""
        missing = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            logger.warning(f"Missing columns: {missing}. Available: {list(df.columns)}")
            return False
        return True
    
    def _ensure_datetime_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure DataFrame has a DatetimeIndex."""
        df = df.copy()
        
        if not isinstance(df.index, pd.DatetimeIndex):
            # Try to find a date column
            date_cols = ['date', 'Date', 'datetime', 'Datetime', 'timestamp', 'Timestamp']
            for col in date_cols:
                if col in df.columns:
                    df[col] = pd.to_datetime(df[col])
                    df.set_index(col, inplace=True)
                    break
            else:
                # Try to convert index
                try:
                    df.index = pd.to_datetime(df.index)
                except Exception:
                    logger.warning("Could not convert index to datetime")
        
        return df
    
    def _convert_to_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert OHLCV columns to numeric types."""
        df = df.copy()
        
        for col in self.REQUIRED_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values with forward fill and interpolation."""
        df = df.copy()
        
        # Check missing percentage
        missing_pct = df[self.REQUIRED_COLUMNS].isnull().sum().sum() / (len(df) * len(self.REQUIRED_COLUMNS))
        
        if missing_pct > self.config.max_missing_pct:
            logger.warning(f"High missing rate: {missing_pct:.1%}")
        
        # Forward fill (limited)
        df[self.REQUIRED_COLUMNS] = df[self.REQUIRED_COLUMNS].ffill(limit=self.config.ffill_limit)
        
        # Backward fill for any remaining at start
        df[self.REQUIRED_COLUMNS] = df[self.REQUIRED_COLUMNS].bfill(limit=self.config.ffill_limit)
        
        # Linear interpolation for any remaining gaps
        df[self.REQUIRED_COLUMNS] = df[self.REQUIRED_COLUMNS].interpolate(method='linear', limit=3)
        
        # Drop any rows still with NaN
        df = df.dropna(subset=self.REQUIRED_COLUMNS)
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove extreme outliers using rolling z-score."""
        df = df.copy()
        
        # Only check price columns for outliers (not volume)
        price_cols = ['Open', 'High', 'Low', 'Close']
        
        for col in price_cols:
            if col not in df.columns:
                continue
            
            # Calculate rolling mean and std
            rolling_mean = df[col].rolling(window=self.config.outlier_window, min_periods=5).mean()
            rolling_std = df[col].rolling(window=self.config.outlier_window, min_periods=5).std()
            
            # Calculate z-score
            z_score = (df[col] - rolling_mean) / (rolling_std + 1e-8)
            
            # Mark outliers
            outliers = z_score.abs() > self.config.outlier_std_threshold
            
            if outliers.sum() > 0:
                logger.debug(f"Removing {outliers.sum()} outliers from {col}")
                df = df[~outliers]
        
        return df
    
    def _validate_data(self, df: pd.DataFrame, errors: List[str]) -> bool:
        """Final validation of cleaned data."""
        
        # Check minimum bars
        if len(df) < self.config.min_bars:
            errors.append(f"Insufficient data: {len(df)} bars (min: {self.config.min_bars})")
            return False
        
        # Check for remaining NaN
        if df[self.REQUIRED_COLUMNS].isnull().any().any():
            errors.append("Data still contains NaN values after cleaning")
            return False
        
        # Check price sanity (OHLC relationship)
        invalid_ohlc = (
            (df['High'] < df['Low']) |
            (df['High'] < df['Open']) |
            (df['High'] < df['Close']) |
            (df['Low'] > df['Open']) |
            (df['Low'] > df['Close'])
        )
        
        if invalid_ohlc.sum() > 0:
            logger.warning(f"Found {invalid_ohlc.sum()} rows with invalid OHLC relationships")
            # Don't fail, just warn
        
        # Check for extreme daily changes
        daily_change = df['Close'].pct_change().abs() * 100
        extreme_changes = daily_change > self.config.max_daily_change_pct
        
        if extreme_changes.sum() > 0:
            logger.warning(f"Found {extreme_changes.sum()} days with >{self.config.max_daily_change_pct}% change")
            # Don't fail, just warn
        
        # Check minimum volume
        avg_volume = df['Volume'].mean()
        if avg_volume < self.config.min_volume:
            logger.warning(f"Low average volume: {avg_volume:.0f}")
            # Don't fail for low volume
        
        return True
    
    def _save_report(
        self,
        ticker: str,
        original_rows: int,
        final_rows: int,
        missing_filled: int,
        outliers_removed: int,
        date_range: Optional[Tuple[datetime, datetime]],
        success: bool,
        errors: List[str]
    ):
        """Save cleaning report."""
        self.reports[ticker] = CleaningReport(
            ticker=ticker,
            original_rows=original_rows,
            final_rows=final_rows,
            missing_filled=missing_filled,
            outliers_removed=outliers_removed,
            date_range=date_range or (datetime.now(), datetime.now()),
            success=success,
            errors=errors
        )
    
    def get_report(self, ticker: str) -> Optional[CleaningReport]:
        """Get cleaning report for a ticker."""
        return self.reports.get(ticker)
    
    def get_all_reports(self) -> Dict[str, CleaningReport]:
        """Get all cleaning reports."""
        return self.reports


# ================================================================
# STANDALONE TEST (works without orchestrator using yfinance)
# ================================================================

async def test_with_orchestrator():
    """Test data cleaner with orchestrator."""
    
    try:
        from quantum_orchestrator_v2 import QuantumOrchestrator
    except ImportError:
        print("❌ quantum_orchestrator_v2.py not found")
        print("   Make sure it's in the same directory")
        return False
    
    print("\n" + "="*70)
    print("DATA CLEANER - TEST (with Orchestrator)")
    print("="*70 + "\n")
    
    tickers = ['TSLA', 'AAPL', 'NVDA']
    
    async with QuantumOrchestrator() as orch:
        cleaner = DataCleaner(orch)
        
        for ticker in tickers:
            print(f"Testing {ticker}...")
            df = await cleaner.clean_ticker(ticker, days=365)
            
            if df is not None:
                report = cleaner.get_report(ticker)
                print(f"  ✓ {report}")
            else:
                print(f"  ❌ Failed to clean {ticker}")
    
    print("\n" + "="*70)
    print("✅ TEST COMPLETE")
    print("="*70 + "\n")
    
    return True


def test_with_yfinance():
    """Test data cleaner with yfinance (no orchestrator needed)."""
    
    try:
        import yfinance as yf
    except ImportError:
        print("❌ yfinance not installed. Run: pip install yfinance")
        return False
    
    print("\n" + "="*70)
    print("DATA CLEANER - TEST (with yfinance)")
    print("="*70 + "\n")
    
    tickers = ['TSLA', 'AAPL', 'NVDA']
    cleaner = DataCleaner()  # No orchestrator
    
    for ticker in tickers:
        print(f"Testing {ticker}...")
        
        # Fetch with yfinance
        df = yf.download(ticker, period="1y", progress=False)
        
        if df.empty:
            print(f"  ❌ Failed to fetch {ticker}")
            continue
        
        # Clean the data
        clean_df = cleaner.clean_dataframe(df, ticker)
        
        if clean_df is not None:
            report = cleaner.get_report(ticker)
            print(f"  ✓ {report}")
        else:
            print(f"  ❌ Failed to clean {ticker}")
    
    print("\n" + "="*70)
    print("✅ TEST COMPLETE")
    print("="*70 + "\n")
    
    return True


if __name__ == "__main__":
    import asyncio
    import sys
    
    print("\n" + "="*70)
    print("DATA CLEANER - MODULE TEST")
    print("="*70)
    
    # Try orchestrator first, fall back to yfinance
    try:
        # Check if orchestrator is available
        from quantum_orchestrator_v2 import QuantumOrchestrator
        print("\n✓ Orchestrator found - testing with API sources\n")
        asyncio.run(test_with_orchestrator())
    except ImportError:
        print("\n⚠️  Orchestrator not found - testing with yfinance\n")
        test_with_yfinance()
