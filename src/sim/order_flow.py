"""Exogenous noise and informed order-flow generators."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.sim.models import CancelOrder, OrderAction, PlaceOrder, Side
from src.sim.order_book import LimitOrderBook
from src.sim.price_process import FairValueProcess


class NoiseTrader:
    """Poisson uninformed order-flow participant generating two-sided liquidity and trades."""

    def __init__(
        self,
        regime_cfg: dict[str, Any],
        tick_size: float,
        rng: np.random.Generator,
        agent_id: str = "noise_trader",
        mid_blend_weight: float | None = None,
        anchor_band_ticks: int | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.buyer_id = f"{agent_id}_buy"
        self.seller_id = f"{agent_id}_sell"
        self.tick_size = float(tick_size)
        self._rng = rng

        self.arrival_rate_hz = float(regime_cfg["noise_arrival_rate_hz"])
        self.market_order_prob = float(regime_cfg["noise_market_order_prob"])
        self.cancel_prob = float(regime_cfg["noise_cancel_prob"])
        self.quote_spread_ticks = int(regime_cfg["noise_quote_spread_ticks"])
        self.size_min = int(regime_cfg["noise_size_min"])
        self.size_max = int(regime_cfg["noise_size_max"])
        self.mid_blend_weight = (
            float(mid_blend_weight)
            if mid_blend_weight is not None
            else float(regime_cfg.get("noise_mid_blend_weight", 0.5))
        )
        self.anchor_band_ticks = (
            int(anchor_band_ticks)
            if anchor_band_ticks is not None
            else int(regime_cfg.get("noise_mid_anchor_band_ticks", 6))
        )

    def participant_id_for_side(self, side: Side) -> str:
        """Return distinct buyer/seller pool IDs so uninformed flow can match across sides."""
        return self.buyer_id if side == "BUY" else self.seller_id

    def next_arrival_delay_ms(self) -> int | None:
        """Sample next Poisson inter-arrival delay in milliseconds."""
        if self.arrival_rate_hz <= 0.0:
            return None
        delay_s = float(self._rng.exponential(1.0 / self.arrival_rate_hz))
        return max(1, int(round(delay_s * 1000.0)))

    def step(
        self,
        t_ms: int,
        book: LimitOrderBook,
        fallback_fair_ticks: int,
    ) -> list[OrderAction]:
        """Generate either a random cancel or a new market/limit order at `t_ms`."""
        _ = t_ms
        resting_ids = list(book.resting_orders_for(self.buyer_id).keys()) + list(
            book.resting_orders_for(self.seller_id).keys()
        )
        if resting_ids and self._rng.random() < self.cancel_prob:
            chosen_idx = int(self._rng.integers(0, len(resting_ids)))
            return [CancelOrder(order_id=resting_ids[chosen_idx])]

        side: Side = "BUY" if self._rng.random() < 0.5 else "SELL"
        size = int(self._rng.integers(self.size_min, self.size_max + 1))

        mid = book.mid_ticks()
        fair_ref = max(1, fallback_fair_ticks)
        band = max(self.anchor_band_ticks, 3 * self.quote_spread_ticks)
        if mid is not None and abs(mid - fair_ref) <= band:
            w = self.mid_blend_weight
            ref_ticks = int(round(w * mid + (1.0 - w) * fair_ref))
        else:
            ref_ticks = fair_ref

        if self._rng.random() < self.market_order_prob:
            mkt_ref = int(round(mid)) if mid is not None else fair_ref
            return [
                PlaceOrder(
                    side=side,
                    price_ticks=max(1, mkt_ref),
                    size=size,
                    order_type="MARKET",
                    tif="IOC",
                    client_tag="noise_mkt",
                )
            ]

        low_off = 1 if self.quote_spread_ticks >= 1 else 0
        offset = int(self._rng.integers(low_off, self.quote_spread_ticks + 1))
        if side == "BUY":
            price_ticks = max(1, ref_ticks - offset)
        else:
            price_ticks = max(1, ref_ticks + offset)
        return [
            PlaceOrder(
                side=side,
                price_ticks=price_ticks,
                size=size,
                order_type="LIMIT",
                tif="GTC",
                client_tag="noise_lmt",
            )
        ]


class InformedTrader:
    """Adversarial informed sniper that trades against stale quotes using future fair value."""

    def __init__(
        self,
        regime_cfg: dict[str, Any],
        tick_size: float,
        rng: np.random.Generator,
        agent_id: str = "informed_trader",
    ) -> None:
        self.agent_id = agent_id
        self.tick_size = float(tick_size)
        self._rng = rng

        self.arrival_rate_hz = float(regime_cfg["informed_arrival_rate_hz"])
        self.horizon_ms = int(regime_cfg["informed_horizon_ms"])
        self.edge_threshold_ticks = int(regime_cfg["informed_edge_threshold_ticks"])
        self.size_min = int(regime_cfg["informed_size_min"])
        self.size_max = int(regime_cfg["informed_size_max"])

    def next_arrival_delay_ms(self) -> int | None:
        """Sample next Poisson inter-arrival delay in milliseconds, or None if disabled."""
        if self.arrival_rate_hz <= 0.0:
            return None
        delay_s = float(self._rng.exponential(1.0 / self.arrival_rate_hz))
        return max(1, int(round(delay_s * 1000.0)))

    def step(
        self,
        t_ms: int,
        book: LimitOrderBook,
        fair_value_process: FairValueProcess,
    ) -> list[OrderAction]:
        """Inspect future fair value and emit an aggressive IOC snipe if edge >= threshold."""
        if self.arrival_rate_hz <= 0.0 or self.size_max <= 0:
            return []

        future_fv = fair_value_process.future_fair_value(t_ms + self.horizon_ms)
        threshold_usd = self.edge_threshold_ticks * self.tick_size

        ba = book.best_ask()
        bb = book.best_bid()

        buy_edge = (future_fv - ba * self.tick_size) if ba is not None else -math.inf
        sell_edge = (bb * self.tick_size - future_fv) if bb is not None else -math.inf

        if buy_edge >= threshold_usd and buy_edge >= sell_edge and ba is not None:
            size = int(self._rng.integers(self.size_min, self.size_max + 1))
            raw_limit = int(math.floor((future_fv - threshold_usd) / self.tick_size + 1e-9))
            limit_ticks = max(ba, max(1, raw_limit))
            return [
                PlaceOrder(
                    side="BUY",
                    price_ticks=limit_ticks,
                    size=size,
                    order_type="LIMIT",
                    tif="IOC",
                    client_tag="informed_buy",
                )
            ]

        if sell_edge >= threshold_usd and bb is not None:
            size = int(self._rng.integers(self.size_min, self.size_max + 1))
            raw_limit = int(math.ceil((future_fv + threshold_usd) / self.tick_size - 1e-9))
            limit_ticks = min(bb, max(1, raw_limit))
            return [
                PlaceOrder(
                    side="SELL",
                    price_ticks=limit_ticks,
                    size=size,
                    order_type="LIMIT",
                    tif="IOC",
                    client_tag="informed_sell",
                )
            ]

        return []
