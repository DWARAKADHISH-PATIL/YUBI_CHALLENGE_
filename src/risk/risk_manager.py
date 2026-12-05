"""Pre-trade risk checks, inventory bounds, rate limiting, and kill switch."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import replace
from typing import Any, Literal

from src.sim.models import (
    CancelAll,
    CancelOrder,
    Fill,
    Order,
    OrderAction,
    PlaceOrder,
    RiskViolation,
)


def _order_qty(order: Order) -> int:
    """Return remaining resting quantity of an Order."""
    return order.remaining_size if order.remaining_size >= 0 else order.size


def reconcile_pnl(fills: list[Fill], mark_price: float) -> tuple[int, float, float]:
    """Recompute (inventory, cash, mtm_pnl) from a fill ledger and mark price."""
    inventory = 0
    cash = 0.0
    for fill in fills:
        if fill.side == "BUY":
            inventory += fill.size
            cash -= fill.price * fill.size + fill.fee
        else:
            inventory -= fill.size
            cash += fill.price * fill.size - fill.fee
    mtm_pnl = cash + inventory * mark_price
    return inventory, cash, mtm_pnl


class RiskManager:
    """Strict pre-trade and post-fill risk gatekeeper for market-making agents."""

    def __init__(self, config: dict[str, Any]) -> None:
        limits = config["risk_limits"]
        self.max_inventory: int = int(limits["max_inventory"])
        self.max_order_size: int = int(limits["max_order_size"])
        self.min_order_size: int = int(limits["min_order_size"])
        self.kill_switch_loss: float = float(limits["kill_switch_loss"])
        self.kill_switch_inventory: int = int(limits["kill_switch_inventory"])
        self.rate_limit_window_ms: int = int(limits["rate_limit_window_ms"])
        self.max_messages_per_window: int = int(limits["max_messages_per_window"])
        self.allow_self_trade: bool = bool(limits["allow_self_trade"])

        self._killed_agents: set[str] = set()
        self._cancel_all_emitted: set[str] = set()
        self._msg_timestamps: dict[str, deque[int]] = {}
        self._violations: list[RiskViolation] = []

    def reset(self) -> None:
        """Clear killed agents, rate-limit windows, and violation logs."""
        self._killed_agents.clear()
        self._cancel_all_emitted.clear()
        self._msg_timestamps.clear()
        self._violations.clear()

    def is_killed(self, agent_id: str) -> bool:
        """Return whether the kill switch has been triggered for agent_id."""
        return agent_id in self._killed_agents

    def record_arrival_rejection(
        self,
        agent_id: str,
        rule: str,
        detail: str,
        timestamp_ms: int,
    ) -> RiskViolation:
        """Log and record a PlaceOrder dropped at matching-engine arrival (halt/kill)."""
        return self._record_violation(
            timestamp_ms=timestamp_ms,
            agent_id=agent_id,
            rule=rule,
            action_taken="REJECTED",
            detail=detail,
        )

    def violations(self, agent_id: str | None = None) -> list[RiskViolation]:
        """Return recorded risk violations, optionally filtered by agent_id."""
        if agent_id is None:
            return list(self._violations)
        return [v for v in self._violations if v.agent_id == agent_id]

    def _record_violation(
        self,
        timestamp_ms: int,
        agent_id: str,
        rule: str,
        action_taken: Literal["REJECTED", "CLIPPED", "KILL_SWITCH"],
        detail: str,
    ) -> RiskViolation:
        """Create, store, and log a RiskViolation."""
        violation = RiskViolation(
            timestamp_ms=timestamp_ms,
            agent_id=agent_id,
            rule=rule,
            action_taken=action_taken,
            detail=detail,
        )
        self._violations.append(violation)
        logging.warning(
            "Risk violation ts=%d agent=%s rule=%s action=%s: %s",
            timestamp_ms,
            agent_id,
            rule,
            action_taken,
            detail,
        )
        return violation

    def _kill_breach_detail(self, inventory: int, mtm_pnl: float) -> str | None:
        """Return breach description if kill switch thresholds are exceeded, else None."""
        reasons: list[str] = []
        if mtm_pnl <= self.kill_switch_loss:
            reasons.append(
                f"mtm_pnl={mtm_pnl:.4f} <= kill_switch_loss={self.kill_switch_loss:.4f}"
            )
        if abs(inventory) > self.kill_switch_inventory:
            reasons.append(
                f"abs(inventory)={abs(inventory)} > kill_switch_inventory={self.kill_switch_inventory}"
            )
        return "; ".join(reasons) if reasons else None

    def check_post_fill_and_mtm(
        self,
        agent_id: str,
        inventory: int,
        mtm_pnl: float,
        timestamp_ms: int,
    ) -> RiskViolation | None:
        """Check post-fill inventory and MTM PnL against kill switch thresholds."""
        if agent_id in self._killed_agents:
            return None
        detail = self._kill_breach_detail(inventory, mtm_pnl)
        if detail is None:
            return None
        self._killed_agents.add(agent_id)
        return self._record_violation(
            timestamp_ms=timestamp_ms,
            agent_id=agent_id,
            rule="KILL_SWITCH",
            action_taken="KILL_SWITCH",
            detail=detail,
        )

    def _handle_killed_actions(
        self,
        agent_id: str,
        actions: list[OrderAction],
        timestamp_ms: int,
        batch_violations: list[RiskViolation],
    ) -> list[OrderAction]:
        """Reject PlaceOrders for killed agents and emit CancelAll() once on trigger."""
        accepted: list[OrderAction] = []
        has_full_cancel_all = False

        for action in actions:
            if isinstance(action, PlaceOrder):
                v = self._record_violation(
                    timestamp_ms=timestamp_ms,
                    agent_id=agent_id,
                    rule="KILL_SWITCH",
                    action_taken="REJECTED",
                    detail=f"PlaceOrder({action.side}, {action.price_ticks}, {action.size}) blocked: kill switch active",
                )
                batch_violations.append(v)
            else:
                if isinstance(action, CancelAll) and action.side is None:
                    if has_full_cancel_all:
                        continue
                    has_full_cancel_all = True
                accepted.append(action)

        if agent_id not in self._cancel_all_emitted:
            if not has_full_cancel_all:
                accepted.append(CancelAll())
            self._cancel_all_emitted.add(agent_id)

        return accepted

    def _prune_rate_window(self, agent_id: str, timestamp_ms: int) -> deque[int]:
        """Return agent's rate-limit timestamp deque pruned to the current window."""
        window = self._msg_timestamps.setdefault(agent_id, deque())
        cutoff = timestamp_ms - self.rate_limit_window_ms
        while window and window[0] < cutoff:
            window.popleft()
        return window

    def _validate_place_order(
        self,
        agent_id: str,
        action: PlaceOrder,
        current_inventory: int,
        timestamp_ms: int,
        resting_buys: dict[str, Order],
        resting_sells: dict[str, Order],
        batch_buys: list[PlaceOrder],
        batch_sells: list[PlaceOrder],
        batch_violations: list[RiskViolation],
    ) -> PlaceOrder | None:
        """Validate and optionally clip a PlaceOrder across Rules 3, 4, and 5."""
        if action.order_type == "LIMIT" and action.price_ticks <= 0:
            batch_violations.append(
                self._record_violation(
                    timestamp_ms=timestamp_ms,
                    agent_id=agent_id,
                    rule="INVALID_PRICE",
                    action_taken="REJECTED",
                    detail=f"LIMIT order price_ticks={action.price_ticks} <= 0",
                )
            )
            return None

        if action.size <= 0 or action.size < self.min_order_size:
            batch_violations.append(
                self._record_violation(
                    timestamp_ms=timestamp_ms,
                    agent_id=agent_id,
                    rule="MIN_ORDER_SIZE",
                    action_taken="REJECTED",
                    detail=f"Order size={action.size} < min_order_size={self.min_order_size}",
                )
            )
            return None

        effective_size = action.size
        if effective_size > self.max_order_size:
            batch_violations.append(
                self._record_violation(
                    timestamp_ms=timestamp_ms,
                    agent_id=agent_id,
                    rule="MAX_ORDER_SIZE",
                    action_taken="CLIPPED",
                    detail=f"Order size={effective_size} clipped to max_order_size={self.max_order_size}",
                )
            )
            effective_size = self.max_order_size

        if action.side == "BUY":
            resting_buy_size = sum(_order_qty(o) for o in resting_buys.values()) + sum(
                o.size for o in batch_buys
            )
            headroom = self.max_inventory - (current_inventory + resting_buy_size)
        else:
            resting_sell_size = sum(_order_qty(o) for o in resting_sells.values()) + sum(
                o.size for o in batch_sells
            )
            headroom = self.max_inventory + current_inventory - resting_sell_size

        if headroom <= 0 or headroom < self.min_order_size:
            batch_violations.append(
                self._record_violation(
                    timestamp_ms=timestamp_ms,
                    agent_id=agent_id,
                    rule="MAX_INVENTORY",
                    action_taken="REJECTED",
                    detail=(
                        f"{action.side} headroom={headroom} insufficient "
                        f"(inventory={current_inventory}, max_inventory={self.max_inventory})"
                    ),
                )
            )
            return None

        if effective_size > headroom:
            batch_violations.append(
                self._record_violation(
                    timestamp_ms=timestamp_ms,
                    agent_id=agent_id,
                    rule="MAX_INVENTORY",
                    action_taken="CLIPPED",
                    detail=(
                        f"{action.side} size={effective_size} clipped to inventory headroom={headroom}"
                    ),
                )
            )
            effective_size = headroom

        if not self.allow_self_trade and action.order_type == "LIMIT":
            if action.side == "BUY":
                sell_prices = [
                    o.price_ticks for o in resting_sells.values() if o.order_type == "LIMIT"
                ] + [o.price_ticks for o in batch_sells if o.order_type == "LIMIT"]
                lowest_sell = min(sell_prices) if sell_prices else None
                if lowest_sell is not None and action.price_ticks >= lowest_sell:
                    batch_violations.append(
                        self._record_violation(
                            timestamp_ms=timestamp_ms,
                            agent_id=agent_id,
                            rule="QUOTES_CROSS_SELF_TRADE",
                            action_taken="REJECTED",
                            detail=(
                                f"BUY price_ticks={action.price_ticks} >= "
                                f"lowest_active_sell_ticks={lowest_sell}"
                            ),
                        )
                    )
                    return None
            else:
                buy_prices = [
                    o.price_ticks for o in resting_buys.values() if o.order_type == "LIMIT"
                ] + [o.price_ticks for o in batch_buys if o.order_type == "LIMIT"]
                highest_buy = max(buy_prices) if buy_prices else None
                if highest_buy is not None and action.price_ticks <= highest_buy:
                    batch_violations.append(
                        self._record_violation(
                            timestamp_ms=timestamp_ms,
                            agent_id=agent_id,
                            rule="QUOTES_CROSS_SELF_TRADE",
                            action_taken="REJECTED",
                            detail=(
                                f"SELL price_ticks={action.price_ticks} <= "
                                f"highest_active_buy_ticks={highest_buy}"
                            ),
                        )
                    )
                    return None

        if effective_size == action.size:
            return action
        return replace(action, size=effective_size)

    def filter_actions(
        self,
        agent_id: str,
        actions: list[OrderAction],
        current_inventory: int,
        mtm_pnl: float,
        timestamp_ms: int,
        resting_orders: dict[str, Order],
        best_bid_ticks: int | None = None,
        best_ask_ticks: int | None = None,
    ) -> tuple[list[OrderAction], list[RiskViolation]]:
        """Enforce all pre-trade risk invariants on an agent's action batch."""
        del best_bid_ticks, best_ask_ticks  # Optional market context; self-trade uses own quotes.
        batch_violations: list[RiskViolation] = []

        if agent_id not in self._killed_agents:
            detail = self._kill_breach_detail(current_inventory, mtm_pnl)
            if detail is not None:
                self._killed_agents.add(agent_id)
                batch_violations.append(
                    self._record_violation(
                        timestamp_ms=timestamp_ms,
                        agent_id=agent_id,
                        rule="KILL_SWITCH",
                        action_taken="KILL_SWITCH",
                        detail=detail,
                    )
                )

        if agent_id in self._killed_agents:
            accepted = self._handle_killed_actions(
                agent_id=agent_id,
                actions=actions,
                timestamp_ms=timestamp_ms,
                batch_violations=batch_violations,
            )
            return accepted, batch_violations

        resting_buys: dict[str, Order] = {}
        resting_sells: dict[str, Order] = {}
        for oid, order in resting_orders.items():
            if order.agent_id != agent_id or _order_qty(order) <= 0:
                continue
            if order.side == "BUY":
                resting_buys[oid] = order
            else:
                resting_sells[oid] = order

        batch_buys: list[PlaceOrder] = []
        batch_sells: list[PlaceOrder] = []
        accepted_actions: list[OrderAction] = []
        window = self._prune_rate_window(agent_id, timestamp_ms)

        # Partition cancels before placements so intra-batch cancels clear resting state first.
        cancels = [a for a in actions if isinstance(a, (CancelOrder, CancelAll))]
        placements = [a for a in actions if isinstance(a, PlaceOrder)]

        for action in (*cancels, *placements):
            if len(window) >= self.max_messages_per_window:
                batch_violations.append(
                    self._record_violation(
                        timestamp_ms=timestamp_ms,
                        agent_id=agent_id,
                        rule="RATE_LIMIT",
                        action_taken="REJECTED",
                        detail=(
                            f"Message rate exceeded max_messages_per_window="
                            f"{self.max_messages_per_window} in {self.rate_limit_window_ms}ms"
                        ),
                    )
                )
                continue

            if isinstance(action, CancelOrder):
                resting_buys.pop(action.order_id, None)
                resting_sells.pop(action.order_id, None)
                window.append(timestamp_ms)
                accepted_actions.append(action)
                continue

            if isinstance(action, CancelAll):
                if action.side is None or action.side == "BUY":
                    resting_buys.clear()
                    batch_buys.clear()
                if action.side is None or action.side == "SELL":
                    resting_sells.clear()
                    batch_sells.clear()
                window.append(timestamp_ms)
                accepted_actions.append(action)
                continue

            validated = self._validate_place_order(
                agent_id=agent_id,
                action=action,
                current_inventory=current_inventory,
                timestamp_ms=timestamp_ms,
                resting_buys=resting_buys,
                resting_sells=resting_sells,
                batch_buys=batch_buys,
                batch_sells=batch_sells,
                batch_violations=batch_violations,
            )
            if validated is None:
                continue

            if validated.side == "BUY":
                batch_buys.append(validated)
            else:
                batch_sells.append(validated)
            window.append(timestamp_ms)
            accepted_actions.append(validated)

        return accepted_actions, batch_violations
