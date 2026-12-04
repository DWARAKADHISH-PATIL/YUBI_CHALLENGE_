"""Shared configuration, quoting, and order-reconciliation helpers for strategies."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from typing import Any

from src.agents.base import MarketMaker
from src.sim.config import load_config
from src.sim.models import (
    CancelAll,
    FillEvent,
    MarketDataEvent,
    OrderAction,
    PlaceOrder,
    TimerEvent,
)


@lru_cache(maxsize=1)
def _default_config() -> dict[str, Any]:
    """Load the baseline assumptions.yaml once as a fallback for partial configs."""
    return load_config()


def resolve_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return a usable config dictionary without hardcoding parameters."""
    if config is None:
        return _default_config()
    required = ("market_structure", "risk_limits", "simulation_horizon", "strategy_defaults")
    if all(section in config for section in required):
        return config
    merged: dict[str, Any] = dict(_default_config())
    merged.update(config)
    return merged


def normalize_size(
    target_size: int,
    lot_size: int,
    min_order_size: int,
    max_order_size: int,
) -> int:
    """Clamp and round an order quantity down to a valid lot multiple."""
    if target_size < min_order_size or lot_size <= 0:
        return 0
    clipped = min(target_size, max_order_size)
    rounded = (clipped // lot_size) * lot_size
    if rounded < min_order_size:
        return 0
    return rounded


class BaseQuotingAgent(MarketMaker):
    """Causal base class adding config resolution and diff-based quote management."""

    _STRATEGY_KEY: str = ""

    def __init__(
        self,
        agent_id: str,
        config: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        resolved = resolve_config(config)
        super().__init__(agent_id, resolved)
        self._overrides: dict[str, Any] = dict(overrides) if overrides else {}
        self._active_bid: tuple[int, int] | None = None
        self._active_ask: tuple[int, int] | None = None
        self._is_halted: bool = False
        self._last_mid_ticks: float | None = None
        self._last_market_event: MarketDataEvent | None = None
        self._last_quote_ts_ms: int | None = None
        self._msg_timestamps: deque[int] = deque()
        self._tick_size: float = 0.0
        self._lot_size: int = 1
        self._max_inventory: int = 0
        self._max_order_size: int = 0
        self._min_order_size: int = 1
        self._rate_limit_window_ms: int = 1000
        self._max_messages_per_window: int = 60
        self._requote_cooldown_ms: int = 50
        self._load_params(resolved)

    def reset(self, seed: int, config: dict[str, Any]) -> None:
        """Reset episode state and reload parameters from the episode config."""
        resolved = resolve_config(config)
        super().reset(seed, resolved)
        self._active_bid = None
        self._active_ask = None
        self._is_halted = False
        self._last_mid_ticks = None
        self._last_market_event = None
        self._last_quote_ts_ms = None
        self._msg_timestamps.clear()
        self._load_params(resolved)

    def _strategy_params(self, config: dict[str, Any]) -> dict[str, Any]:
        """Read strategy defaults from config and apply instance overrides."""
        defaults_root = config.get("strategy_defaults")
        if not isinstance(defaults_root, dict) or self._STRATEGY_KEY not in defaults_root:
            defaults_root = _default_config()["strategy_defaults"]
        base_params = dict(defaults_root[self._STRATEGY_KEY])
        base_params.update(self._overrides)
        return base_params

    def _load_params(self, config: dict[str, Any]) -> None:
        """Populate common market-structure, risk, and rate-pacing parameters."""
        defaults = _default_config()
        ms = config.get("market_structure") or defaults["market_structure"]
        rl = config.get("risk_limits") or defaults["risk_limits"]
        lat = config.get("latency_model") or defaults["latency_model"]
        self._tick_size = float(ms["tick_size"])
        self._lot_size = int(ms["lot_size"])
        self._max_inventory = int(rl["max_inventory"])
        self._max_order_size = int(rl["max_order_size"])
        self._min_order_size = int(rl["min_order_size"])
        self._rate_limit_window_ms = max(1, int(rl["rate_limit_window_ms"]))
        self._max_messages_per_window = max(1, int(rl["max_messages_per_window"]))
        # Pace routine micro-flicker requotes to avoid self-induced BBO ping-pong
        # while staying safely inside the rolling message budget.
        budget_interval = self._rate_limit_window_ms // max(1, self._max_messages_per_window // 3)
        lat_floor = int(round(max(float(lat["order_latency_mean_ms"]), float(lat["cancel_latency_mean_ms"])) * 2.0))
        self._requote_cooldown_ms = max(1, budget_interval, lat_floor)

    def _resolve_mid_ticks(self, event: MarketDataEvent) -> float | None:
        """Extract observable mid in ticks, falling back to last trade on one-sided books."""
        if event.mid_ticks is not None:
            self._last_mid_ticks = event.mid_ticks
            return event.mid_ticks
        if event.last_trade_price_ticks is not None:
            mid = float(event.last_trade_price_ticks)
            self._last_mid_ticks = mid
            return mid
        return self._last_mid_ticks

    def _update_market_state(self, event: MarketDataEvent) -> float | None:
        """Update any strategy-specific causal estimators and return observable mid ticks."""
        return self._resolve_mid_ticks(event)

    def _compute_target_quotes(
        self,
        event: MarketDataEvent,
        mid_ticks: float,
    ) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        """Return desired `(bid_ticks, bid_size)` and `(ask_ticks, ask_size)` quotes."""
        raise NotImplementedError

    def _prune_and_check_budget(self, timestamp_ms: int, needed: int) -> bool:
        """Return True if `needed` messages fit within the causal rate-limit window."""
        cutoff = timestamp_ms - self._rate_limit_window_ms
        while self._msg_timestamps and self._msg_timestamps[0] < cutoff:
            self._msg_timestamps.popleft()
        # Keep 1-message reserve for emergency halt CancelAll.
        reserve = 1 if self._max_messages_per_window > 3 else 0
        return len(self._msg_timestamps) + needed <= (self._max_messages_per_window - reserve)

    def _record_sent(self, timestamp_ms: int, count: int) -> None:
        """Record `count` sent messages in the causal rate-limit deque."""
        for _ in range(count):
            self._msg_timestamps.append(timestamp_ms)

    def _should_skip_for_cooldown(
        self,
        timestamp_ms: int,
        target_bid: tuple[int, int] | None,
        target_ask: tuple[int, int] | None,
        allow_cooldown_bypass: bool,
    ) -> bool:
        """Skip minor 1-tick flicker requotes inside the latency/pacing cooldown."""
        if self._last_quote_ts_ms is None:
            return False
        elapsed = timestamp_ms - self._last_quote_ts_ms
        if elapsed >= self._requote_cooldown_ms:
            return False
        if elapsed <= 0:
            # Avoid multiple requotes at the exact same timestamp except on fills.
            return not allow_cooldown_bypass
        if allow_cooldown_bypass:
            return False
        # Bypass cooldown only if a resting side is missing or price jumped >= 2 ticks.
        if (target_bid is not None and self._active_bid is None) or (
            target_ask is not None and self._active_ask is None
        ):
            return False
        bid_jump = (
            abs(target_bid[0] - self._active_bid[0]) >= 2
            if (target_bid is not None and self._active_bid is not None)
            else False
        )
        ask_jump = (
            abs(target_ask[0] - self._active_ask[0]) >= 2
            if (target_ask is not None and self._active_ask is not None)
            else False
        )
        return not (bid_jump or ask_jump)

    def _reconcile_quotes(
        self,
        target_bid: tuple[int, int] | None,
        target_ask: tuple[int, int] | None,
        timestamp_ms: int,
        allow_cooldown_bypass: bool = False,
    ) -> list[OrderAction]:
        """Emit minimal cancel/place actions only for sides whose quote changed."""
        bid_changed = target_bid != self._active_bid
        ask_changed = target_ask != self._active_ask
        if not bid_changed and not ask_changed:
            return []

        if self._should_skip_for_cooldown(
            timestamp_ms, target_bid, target_ask, allow_cooldown_bypass
        ):
            return []

        actions: list[OrderAction] = []
        need_cancel_bid = bid_changed and self._active_bid is not None
        need_cancel_ask = ask_changed and self._active_ask is not None

        if need_cancel_bid and need_cancel_ask:
            actions.append(CancelAll())
        elif need_cancel_bid:
            actions.append(CancelAll(side="BUY"))
        elif need_cancel_ask:
            actions.append(CancelAll(side="SELL"))

        if bid_changed and target_bid is not None:
            actions.append(
                PlaceOrder(
                    side="BUY",
                    price_ticks=target_bid[0],
                    size=target_bid[1],
                    order_type="LIMIT",
                    tif="GTC",
                )
            )
        if ask_changed and target_ask is not None:
            actions.append(
                PlaceOrder(
                    side="SELL",
                    price_ticks=target_ask[0],
                    size=target_ask[1],
                    order_type="LIMIT",
                    tif="GTC",
                )
            )

        if not self._prune_and_check_budget(timestamp_ms, len(actions)):
            return []

        self._record_sent(timestamp_ms, len(actions))
        self._last_quote_ts_ms = timestamp_ms
        self._active_bid = target_bid
        self._active_ask = target_ask
        return actions

    def on_market_data(self, event: MarketDataEvent) -> list[OrderAction]:
        """Cancel on halt, update causal estimators, and reconcile target quotes."""
        self._last_market_event = event
        if event.halted:
            if not self._is_halted:
                self._is_halted = True
                self._active_bid = None
                self._active_ask = None
                self._record_sent(event.timestamp_ms, 1)
                return [CancelAll()]
            return []

        self._is_halted = False
        mid_ticks = self._update_market_state(event)
        if mid_ticks is None:
            return []
        target_bid, target_ask = self._compute_target_quotes(event, mid_ticks)
        return self._reconcile_quotes(target_bid, target_ask, event.timestamp_ms)

    def on_fill(self, event: FillEvent) -> list[OrderAction]:
        """Update inventory/cash, decrement resting quote size, and requote if needed."""
        super().on_fill(event)
        fill = event.fill
        if fill.side == "BUY" and self._active_bid is not None:
            px, rem = self._active_bid
            new_rem = rem - fill.size
            self._active_bid = (px, new_rem) if new_rem > 0 else None
        elif fill.side == "SELL" and self._active_ask is not None:
            px, rem = self._active_ask
            new_rem = rem - fill.size
            self._active_ask = (px, new_rem) if new_rem > 0 else None

        if self._is_halted or self._last_market_event is None or self._last_mid_ticks is None:
            return []
        target_bid, target_ask = self._compute_target_quotes(
            self._last_market_event, self._last_mid_ticks
        )
        return self._reconcile_quotes(
            target_bid,
            target_ask,
            event.timestamp_ms,
            allow_cooldown_bypass=True,
        )

    def on_timer(self, event: TimerEvent) -> list[OrderAction]:
        """Refresh quotes on timer wakeup if any side needs replenishment."""
        if self._is_halted or self._last_market_event is None or self._last_mid_ticks is None:
            return []
        target_bid, target_ask = self._compute_target_quotes(
            self._last_market_event, self._last_mid_ticks
        )
        return self._reconcile_quotes(target_bid, target_ask, event.timestamp_ms)
