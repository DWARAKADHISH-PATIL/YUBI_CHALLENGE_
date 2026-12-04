"""Inventory-skewed market maker shifting quote center linearly with inventory."""

from __future__ import annotations

from typing import Any

from src.agents._common import BaseQuotingAgent, normalize_size
from src.sim.models import MarketDataEvent


class InventorySkewAgent(BaseQuotingAgent):
    """Shifts quote center by `-inventory * skew_ticks_per_share` around mid_ticks.

    Preserves `base_half_spread_ticks` half-spread, enforces `bid_ticks < ask_ticks`
    with strictly positive prices, and clips order size to `max_inventory`.
    """

    _STRATEGY_KEY = "inventory_skew"

    def _load_params(self, config: dict[str, Any]) -> None:
        super()._load_params(config)
        params = self._strategy_params(config)
        self._base_half_spread_ticks = float(params["base_half_spread_ticks"])
        self._skew_ticks_per_share = float(params["skew_ticks_per_share"])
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

        center = mid_ticks - self.inventory * self._skew_ticks_per_share
        bid_ticks = max(1, round(center - self._base_half_spread_ticks))
        ask_ticks = max(bid_ticks + 1, round(center + self._base_half_spread_ticks))

        bid_size = normalize_size(
            min(self._quote_size, self._max_inventory - self.inventory),
            self._lot_size,
            self._min_order_size,
            self._max_order_size,
        )
        ask_size = normalize_size(
            min(self._quote_size, self._max_inventory + self.inventory),
            self._lot_size,
            self._min_order_size,
            self._max_order_size,
        )
        bid_target = (bid_ticks, bid_size) if bid_size > 0 else None
        ask_target = (ask_ticks, ask_size) if ask_size > 0 else None
        return bid_target, ask_target
