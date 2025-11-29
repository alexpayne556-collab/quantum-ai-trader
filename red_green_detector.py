# ================================================================
# MODULE 1 v2: RED/GREEN DETECTOR (PATTERN B - TECHNICAL ALIGNMENT)
# Backend module for production use
# ================================================================

"""
Red/Green Detector Module (Pattern B)

Finds GREEN stocks with HEALTHY uptrends using:
- Perfect EMA alignment (EMA20 > EMA50 > EMA200)
- Positive MACD histogram
- Room in Bollinger Bands (not overbought)

Usage:
    from red_green_detector import RedGreenDetector
    detector = RedGreenDetector()
    results = detector.scan()
"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
import numpy as np
import yfinance as yf
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load .env at module import time
_possible_env_paths = [
    Path(__file__).parent / ".env",
    Path(__file__).parent.parent / ".env",
    Path("E:/quantum-ai-trader-v1.1/.env"),
]
for _env_path in _possible_env_paths:
    if _env_path.exists():
        load_dotenv(_env_path)
        logger.debug(f"✓ Loaded environment from: {_env_path}")
        break


@dataclass
class PatternBMetrics:
    """Metrics calculated for Pattern B analysis."""
    price: float
    weekly_change: float
    rsi: float
    ema20: float
    ema50: float
    ema200: float
    macd_hist: float
    macd_signal: float
    bb_position: float
    bb_upper: float
    bb_lower: float


@dataclass
class ScanCandidate:
    """A candidate stock from the scan."""
    ticker: str
    score: float
    price: float
    weekly_change: float
    rsi: float
    bb_position: float
    reasons: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)


class RedGreenDetector:
    """
    Red/Green Detector using Pattern B (Technical Alignment).
    
    Identifies stocks with healthy uptrends based on:
    - EMA alignment (EMA20 > EMA50 > EMA200)
    - MACD histogram positivity
    - Bollinger Band positioning
    """
    
    DEFAULT_TICKERS = [
        "NVDA", "TSLA", "PLTR", "MSTR", "COIN", "MARA", "RIOT",
        "XPEV", "NIO", "LCID", "F", "SOFI", "IONQ", "CLSK"
    ]
    
    def __init__(
        self,
        tickers: Optional[List[str]] = None,
        min_score: int = 60,
        period: str = "60d",
        min_data_points: int = 30
    ):
        """
        Initialize the Red/Green Detector.
        
        Args:
            tickers: List of tickers to scan. Defaults to built-in list.
            min_score: Minimum score threshold (0-100). Default 60.
            period: Data period to fetch. Default "60d".
            min_data_points: Minimum data points required. Default 30.
        """
        self.tickers = tickers or self.DEFAULT_TICKERS
        self.min_score = min_score
        self.period = period
        self.min_data_points = min_data_points
        self._data_cache: Dict[str, pd.DataFrame] = {}
        
        # Check for API keys (optional - yfinance works without)
        self._check_api_keys()
    
    def _check_api_keys(self):
        """Check for available API keys (informational only)."""
        api_keys = {
            'POLYGON_API_KEY': os.getenv('POLYGON_API_KEY'),
            'FMP_API_KEY': os.getenv('FMP_API_KEY'),
            'ALPHAVANTAGE_API_KEY': os.getenv('ALPHAVANTAGE_API_KEY'),
        }
        valid_keys = [k for k, v in api_keys.items() if v and len(v) > 10]
        if valid_keys:
            logger.debug(f"Available API keys: {valid_keys}")
        else:
            logger.debug("No API keys found - using yfinance (free)")
    
    def fetch_data(self, progress: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Fetch price data for all tickers.
        
        Args:
            progress: Show download progress. Default False.
            
        Returns:
            Dictionary mapping ticker to DataFrame.
        """
        logger.info(f"📊 Loading {len(self.tickers)} tickers ({self.period})...")
        
        self._data_cache = {}
        
        for ticker in self.tickers:
            try:
                df = yf.download(ticker, period=self.period, progress=progress)
                if not df.empty and len(df) >= self.min_data_points:
                    self._data_cache[ticker] = df
                    logger.debug(f"  ✓ {ticker}: {len(df)} bars")
            except Exception as e:
                logger.warning(f"  ✗ {ticker}: {e}")
        
        logger.info(f"✓ Loaded {len(self._data_cache)} tickers")
        return self._data_cache
    
    def _analyze_pattern_b(self, df: pd.DataFrame) -> PatternBMetrics:
        """
        Calculate Pattern B metrics for a single stock.
        
        Args:
            df: Price DataFrame with OHLCV data.
            
        Returns:
            PatternBMetrics with all calculated values.
        """
        close_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        close = df[close_col].astype(float)
        
        # EMA calculations
        ema20 = close.ewm(span=20, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()
        ema200 = close.ewm(span=200, adjust=False).mean()
        
        ema20_val = float(ema20.iloc[-1])
        ema50_val = float(ema50.iloc[-1])
        ema200_val = float(ema200.iloc[-1])
        
        # MACD
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        macd_hist = macd - signal
        
        macd_hist_val = float(macd_hist.iloc[-1])
        macd_signal_val = float(signal.iloc[-1])
        
        # Bollinger Bands
        sma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        bb_upper = sma20 + 2 * std20
        bb_lower = sma20 - 2 * std20
        
        bb_upper_val = float(bb_upper.iloc[-1])
        bb_lower_val = float(bb_lower.iloc[-1])
        bb_width = bb_upper_val - bb_lower_val
        
        close_val = float(close.iloc[-1])
        if bb_width > 0:
            bb_position = ((close_val - bb_lower_val) / bb_width) * 100.0
        else:
            bb_position = 50.0
        
        # Weekly change
        close_5d_ago = float(close.iloc[-6]) if len(close) >= 6 else float(close.iloc[0])
        weekly_change = ((close_val - close_5d_ago) / close_5d_ago) * 100.0
        
        # RSI
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        rsi_val = float(rsi.iloc[-1])
        
        return PatternBMetrics(
            price=close_val,
            weekly_change=weekly_change,
            rsi=rsi_val,
            ema20=ema20_val,
            ema50=ema50_val,
            ema200=ema200_val,
            macd_hist=macd_hist_val,
            macd_signal=macd_signal_val,
            bb_position=bb_position,
            bb_upper=bb_upper_val,
            bb_lower=bb_lower_val,
        )
    
    def _score_pattern_b(self, metrics: PatternBMetrics) -> tuple[float, List[str]]:
        """
        Score a stock based on Pattern B criteria.
        
        Args:
            metrics: PatternBMetrics for the stock.
            
        Returns:
            Tuple of (score, list of reasons).
        """
        score = 0.0
        reasons = []
        
        # EMA alignment (max 40 points)
        if metrics.ema20 > metrics.ema50 and metrics.ema50 > metrics.ema200:
            score += 40
            reasons.append("Perfect: EMA20 > EMA50 > EMA200")
        elif metrics.ema20 > metrics.ema50:
            score += 25
            reasons.append("Good: EMA20 > EMA50")
        
        # MACD (max 20 points)
        if metrics.macd_hist > 0:
            score += 20
            reasons.append("MACD histogram positive")
        elif metrics.macd_hist > -0.1:
            score += 10
            reasons.append("MACD near positive")
        
        # Bollinger Band positioning (max 20 points)
        if 50 < metrics.bb_position < 80:
            score += 20
            reasons.append(f"BB position {metrics.bb_position:.0f}% (room to run)")
        elif 40 < metrics.bb_position < 60:
            score += 10
            reasons.append(f"BB position {metrics.bb_position:.0f}% (middle)")
        
        return score, reasons
    
    def scan(self, fetch_fresh: bool = True) -> List[ScanCandidate]:
        """
        Scan all tickers and return candidates meeting the score threshold.
        
        Args:
            fetch_fresh: Fetch fresh data. Set False to use cached data.
            
        Returns:
            List of ScanCandidate objects sorted by score (descending).
        """
        if fetch_fresh or not self._data_cache:
            self.fetch_data()
        
        logger.info(f"📈 Calculating Pattern B (Technical Alignment)...")
        
        candidates = []
        
        for ticker, df in self._data_cache.items():
            try:
                metrics = self._analyze_pattern_b(df)
                score, reasons = self._score_pattern_b(metrics)
                
                if score >= self.min_score:
                    candidates.append(ScanCandidate(
                        ticker=ticker,
                        score=score,
                        price=metrics.price,
                        weekly_change=metrics.weekly_change,
                        rsi=metrics.rsi,
                        bb_position=metrics.bb_position,
                        reasons=reasons,
                    ))
            except Exception as e:
                logger.warning(f"  ✗ {ticker}: {e}")
        
        # Sort by score descending
        candidates.sort(key=lambda x: x.score, reverse=True)
        
        logger.info(f"✓ Found {len(candidates)} candidates (score >= {self.min_score})")
        return candidates
    
    def get_results_dataframe(self, candidates: Optional[List[ScanCandidate]] = None) -> pd.DataFrame:
        """
        Convert scan results to a DataFrame.
        
        Args:
            candidates: List of candidates. If None, runs a fresh scan.
            
        Returns:
            DataFrame with scan results.
        """
        if candidates is None:
            candidates = self.scan()
        
        if not candidates:
            return pd.DataFrame()
        
        return pd.DataFrame([
            {
                'ticker': c.ticker,
                'score': c.score,
                'price': c.price,
                'weekly_pct': c.weekly_change,
                'rsi': c.rsi,
                'bb_position': c.bb_position,
                'reasons': '; '.join(c.reasons),
                'timestamp': c.timestamp,
            }
            for c in candidates
        ])
    
    def print_report(self, candidates: Optional[List[ScanCandidate]] = None):
        """
        Print a formatted report of scan results.
        
        Args:
            candidates: List of candidates. If None, runs a fresh scan.
        """
        if candidates is None:
            candidates = self.scan()
        
        print("\n" + "=" * 80)
        print("GREEN STOCKS WITH HEALTHY UPTRENDS (Pattern B)")
        print("=" * 80)
        
        if not candidates:
            print(f"\n⚠️ No candidates found with score >= {self.min_score}")
            print("This is normal on flat or red days")
            print("=" * 80)
            return
        
        print(f"\n{'RANK':<6} {'TICKER':<8} {'SCORE':<8} {'PRICE':<10} {'WEEK%':<10} {'RSI':<8} {'BB%':<8}")
        print("-" * 80)
        
        for i, c in enumerate(candidates):
            print(f"{i+1:<6} {c.ticker:<8} {c.score:<8.0f} "
                  f"${c.price:<9.2f} {c.weekly_change:>8.1f}% {c.rsi:<7.0f} {c.bb_position:>6.0f}%")
        
        print("\n" + "=" * 80)
        print("TOP RECOMMENDATIONS FOR OVERNIGHT HOLD")
        print("=" * 80)
        
        top_3 = candidates[:3]
        
        for i, c in enumerate(top_3):
            print(f"\n{i+1}. {c.ticker} (Score: {c.score:.0f}/100)")
            print(f"   Price: ${c.price:.2f}")
            print(f"   Weekly: {c.weekly_change:+.1f}%")
            print(f"   RSI: {c.rsi:.0f}")
            print(f"   BB Position: {c.bb_position:.0f}% (0=lower band, 100=upper band)")
            print(f"   Why it's GREEN:")
            for reason in c.reasons:
                print(f"     ✓ {reason}")
        
        print("\n" + "=" * 80)
        print("✅ MODULE 1 v2 COMPLETE - READY FOR ENTRY")
        print("=" * 80)
        print(f"\nTop candidate: {top_3[0].ticker}")
        print(f"Expected to continue uptrend through overnight hold")
        print(f"\nNEXT: Run EOD Confirmation Engine at 3:45 PM to validate")
        print("=" * 80)


# ============================================================================
# API FUNCTIONS (for integration with other modules)
# ============================================================================

def scan_for_green_stocks(
    tickers: Optional[List[str]] = None,
    min_score: int = 60
) -> List[Dict[str, Any]]:
    """
    Convenience function to scan for green stocks.
    
    Args:
        tickers: Optional list of tickers to scan.
        min_score: Minimum score threshold.
        
    Returns:
        List of dictionaries with scan results.
    """
    detector = RedGreenDetector(tickers=tickers, min_score=min_score)
    candidates = detector.scan()
    
    return [
        {
            'ticker': c.ticker,
            'score': c.score,
            'price': c.price,
            'weekly_pct': c.weekly_change,
            'rsi': c.rsi,
            'bb_position': c.bb_position,
            'reasons': c.reasons,
            'timestamp': c.timestamp.isoformat(),
        }
        for c in candidates
    ]


def get_top_candidates(n: int = 3, min_score: int = 60) -> List[Dict[str, Any]]:
    """
    Get top N candidates from a scan.
    
    Args:
        n: Number of top candidates to return.
        min_score: Minimum score threshold.
        
    Returns:
        List of top N candidates as dictionaries.
    """
    results = scan_for_green_stocks(min_score=min_score)
    return results[:n]


# ============================================================================
# MAIN (for testing)
# ============================================================================

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    
    print("=" * 80)
    print("MODULE 1 v2: RED/GREEN DETECTOR (PATTERN B)")
    print("=" * 80)
    print("\nFinding GREEN stocks with HEALTHY uptrends")
    print("(Perfect EMA alignment + Positive MACD + Room in Bollinger Bands)")
    print("=" * 80)
    
    # Run the detector
    detector = RedGreenDetector()
    candidates = detector.scan()
    detector.print_report(candidates)
