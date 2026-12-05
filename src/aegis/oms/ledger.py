"""Idempotent position, cash, fee, and PnL ledger matching exchange accounting.

Invariants (`INV-08`):
    - Deduplicates by `exec_id`; duplicate fill delivery cannot alter cash or position.
    - Matches `apply_fills_to_accounts` exact fee/cash convention.
"""

from __future__ import annotations

from aegis.core.types import Fill, Side


class PositionLedger:
    """Tracks local inventory, cash, fees, fills, and mark-to-market equity."""

    def __init__(self, *, starting_capital: float = 0.0) -> None:
        self.starting_capital = float(starting_capital)
        self.inventory: int = 0
        self.cash: float = 0.0
        self.fees_paid: float = 0.0
        self.fill_count: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.volume_shares: int = 0
        self._seen_exec_ids: set[str] = set()

    def apply_fill(self, fill: Fill) -> bool:
        """Record `Fill` idempotently by `exec_id`; return True iff applied."""
        if fill.exec_id in self._seen_exec_ids:
            return False
        self._seen_exec_ids.add(fill.exec_id)

        notional = fill.qty * fill.price
        if fill.side == Side.BUY:
            self.inventory += fill.qty
            self.cash -= notional + fill.fee
        else:
            self.inventory -= fill.qty
            self.cash += notional - fill.fee
        self.fees_paid += fill.fee
        self.fill_count += 1
        self.volume_shares += fill.qty
        if fill.is_maker:
            self.maker_fills += 1
        else:
            self.taker_fills += 1
        return True

    def pnl(self, mark_price: float) -> float:
        """Cumulative trading PnL valued at `mark_price`."""
        return self.cash + self.inventory * mark_price

    def equity(self, mark_price: float) -> float:
        """Total equity (`starting_capital + trading_pnl`)."""
        return self.starting_capital + self.pnl(mark_price)
