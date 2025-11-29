"""Kelly-based position sizing utilities for Quantum Forecaster v6.3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class KellyInputs:
    """Locked statistical inputs for the kelly formula."""

    win_rate: float = 0.667  # 66.7%
    avg_win: float = 0.025  # +2.5% per winning trade
    avg_loss: float = 0.008  # -0.8% per losing trade
    max_fraction: float = 0.30  # cap exposure to 30% of capital
    min_fraction: float = 0.0


class KellyPositionSizer:
    """Computes optimal position sizes using the Kelly Criterion."""

    def __init__(self, inputs: KellyInputs | None = None) -> None:
        self.inputs = inputs or KellyInputs()

    def kelly_fraction(self) -> float:
        """Return the Kelly fraction constrained between min and max."""

        w = self.inputs.win_rate
        l = 1.0 - w
        avg_win = self.inputs.avg_win
        avg_loss = self.inputs.avg_loss

        if avg_win <= 0 or avg_loss <= 0:
            return self.inputs.min_fraction

        raw_fraction = (w * avg_win - l * avg_loss) / avg_win
        fraction = max(self.inputs.min_fraction, raw_fraction)
        fraction = min(fraction, self.inputs.max_fraction)
        return fraction

    def position_size(self, capital: float) -> float:
        """Return the dollar amount to allocate given current capital."""

        capital = max(capital, 0.0)
        return capital * self.kelly_fraction()

    def report(self, capital: float) -> Dict[str, float]:
        """Helper for dashboards/tests to inspect sizing outputs."""

        fraction = self.kelly_fraction()
        return {
            "kelly_fraction": fraction,
            "allocated_capital": self.position_size(capital),
            "win_rate": self.inputs.win_rate,
            "avg_win": self.inputs.avg_win,
            "avg_loss": self.inputs.avg_loss,
        }


if __name__ == "__main__":
    sizer = KellyPositionSizer()
    capital = 100_000
    print(sizer.report(capital))
