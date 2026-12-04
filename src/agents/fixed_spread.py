"""Fixed-spread market maker with hard inventory-cap side suppression."""

from __future__ import annotations

import math
from typing import Any

from src.agents._common import BaseQuotingAgent, normalize_size
from src.sim.models import MarketDataEvent


class FixedSpreadAgent(BaseQuotingAgent):
    """Quotes a constant half-spread around observable mid_ticks.

    Cancels stale quotes before posting updated symmetric levels and stops
    quoting whichever side would breach `risk_limits.max_inventory`.
    """

    _STRATEGY_KEY = "fixed_spread"

    def _load_params(self, config: dict[str, Any]) -> None:
        super()._load_params(config)
        params = self._strategy_params(config)
        self._half_spread_ticks = float(params["half_spread_ticks"])
        self._quote_size = normalize_size(
            int(params["quote_size"]),
            self._lot_size,
            self._min_order_size,
            self._max_order_size,
        )

    def _compute_target_quotes(
        self,
        event: MarketDataEvent,
        mid_ticks: float,
    ) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        if self._quote_size <= 0:
            return None, None
        bid_ticks = max(1, math.floor(mid_ticks - self._half_spread_ticks))
        ask_ticks = max(bid_ticks + 1, math.ceil(mid_ticks + self._half_spread_ticks))

        bid_target = (
            (bid_ticks, self._quote_size)
            if self.inventory + self._quote_size <= self._max_inventory
            else None
        )
        ask_target = (
            (ask_ticks, self._quote_size)
            if self.inventory - self._quote_size >= -self._max_inventory
            else None
        )
        return bid_target, ask_target
