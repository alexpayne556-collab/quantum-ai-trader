"""Exit management utilities for Quantum Forecaster v6.3."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Optional


@dataclass
class ExitConfig:
    profit_target: float = 0.08
    stop_loss: float = 0.02
    max_hold_days: int = 18
    trailing_trigger: float = 0.05
    trailing_distance: float = 0.01


@dataclass
class PositionState:
    entry_price: float
    shares: float
    entry_time: datetime
    max_price: float = field(init=False)
    trailing_stop: Optional[float] = None

    def __post_init__(self) -> None:
        self.max_price = self.entry_price


class ExitManager:
    def __init__(self, config: ExitConfig | None = None) -> None:
        self.config = config or ExitConfig()
        self.positions: Dict[str, PositionState] = {}

    def open_position(self, trade_id: str, entry_price: float, shares: float, ts: Optional[datetime] = None) -> None:
        self.positions[trade_id] = PositionState(entry_price, shares, ts or datetime.utcnow())

    def close_position(self, trade_id: str) -> None:
        self.positions.pop(trade_id, None)

    def _calc_return(self, entry_price: float, current_price: float) -> float:
        return (current_price - entry_price) / (entry_price + 1e-8)

    def evaluate(self, trade_id: str, current_price: float, ts: Optional[datetime] = None) -> Optional[Dict[str, str | float]]:
        if trade_id not in self.positions:
            return None

        state = self.positions[trade_id]
        ts = ts or datetime.utcnow()
        pnl_pct = self._calc_return(state.entry_price, current_price)
        days_held = (ts - state.entry_time).days

        reason: Optional[str] = None

        if pnl_pct >= self.config.profit_target:
            reason = "profit_target"
        elif pnl_pct <= -self.config.stop_loss:
            reason = "stop_loss"
        elif days_held >= self.config.max_hold_days:
            reason = "time_exit"
        else:
            if current_price > state.max_price:
                state.max_price = current_price
                if pnl_pct >= self.config.trailing_trigger:
                    state.trailing_stop = state.max_price * (1 - self.config.trailing_distance)

            if state.trailing_stop and current_price <= state.trailing_stop:
                reason = "trailing_stop"

        if reason:
            exit_payload = {
                "trade_id": trade_id,
                "reason": reason,
                "exit_price": current_price,
                "pnl_pct": pnl_pct,
                "days_held": days_held,
            }
            self.close_position(trade_id)
            return exit_payload

        return None


if __name__ == "__main__":
    manager = ExitManager()
    tid = "TSLA-001"
    manager.open_position(tid, 100, 10)
    print(manager.evaluate(tid, 108))
