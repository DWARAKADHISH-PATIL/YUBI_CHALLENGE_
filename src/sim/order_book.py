"""Price-time priority Limit Order Book (LOB) with self-trade prevention."""

from __future__ import annotations

import bisect
from collections import defaultdict, deque
from typing import Any

from src.sim.models import BookLevel, Fill, Order, Side


class LimitOrderBook:
    """Continuous double-auction limit order book with FIFO price-time priority.

    All prices are represented in integer ticks (`price_ticks`) to guarantee exact
    ordering and zero floating-point drift.
    """

    def __init__(
        self,
        tick_size: float,
        maker_fee_bps: float = 0.0,
        taker_fee_bps: float = 0.0,
        allow_self_trade: bool = False,
    ) -> None:
        if tick_size <= 0.0:
            raise ValueError(f"tick_size must be positive, got {tick_size}")
        self.tick_size = float(tick_size)
        self.maker_fee_bps = float(maker_fee_bps)
        self.taker_fee_bps = float(taker_fee_bps)
        self.allow_self_trade = bool(allow_self_trade)

        self._bids: dict[int, deque[Order]] = {}
        self._asks: dict[int, deque[Order]] = {}
        self._bid_prices: list[int] = []  # Sorted ascending; best bid is [-1]
        self._ask_prices: list[int] = []  # Sorted ascending; best ask is [0]
        self._bid_sizes: dict[int, int] = {}
        self._ask_sizes: dict[int, int] = {}

        self._orders: dict[str, Order] = {}
        self._agent_orders: dict[str, dict[str, Order]] = defaultdict(dict)

        self._fill_seq: int = 0
        self.fill_ledger: list[Fill] = []
        self.stp_events: list[dict[str, Any]] = []
        self.last_trade_price_ticks: int | None = None
        self.last_trade_size: int | None = None
        self.last_trade_side: Side | None = None

    def best_bid(self) -> int | None:
        """Return the highest bid price in ticks, or None if bid side is empty."""
        return self._bid_prices[-1] if self._bid_prices else None

    def best_ask(self) -> int | None:
        """Return the lowest ask price in ticks, or None if ask side is empty."""
        return self._ask_prices[0] if self._ask_prices else None

    def mid_ticks(self) -> float | None:
        """Return the mid-price in ticks when both sides of the book are non-empty."""
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is not None and ba is not None:
            return 0.5 * (bb + ba)
        return None

    def top_levels(self, depth: int) -> tuple[tuple[BookLevel, ...], tuple[BookLevel, ...]]:
        """Return top `depth` aggregated bid and ask levels in O(depth) time."""
        if depth <= 0:
            return ((), ())

        bid_levels: list[BookLevel] = []
        for price_ticks in reversed(self._bid_prices):
            if len(bid_levels) >= depth:
                break
            bid_levels.append(
                BookLevel(
                    price_ticks=price_ticks,
                    price=price_ticks * self.tick_size,
                    total_size=self._bid_sizes[price_ticks],
                    order_count=len(self._bids[price_ticks]),
                )
            )

        ask_levels: list[BookLevel] = []
        for price_ticks in self._ask_prices[:depth]:
            ask_levels.append(
                BookLevel(
                    price_ticks=price_ticks,
                    price=price_ticks * self.tick_size,
                    total_size=self._ask_sizes[price_ticks],
                    order_count=len(self._asks[price_ticks]),
                )
            )

        return (tuple(bid_levels), tuple(ask_levels))

    def resting_orders_for(self, agent_id: str) -> dict[str, Order]:
        """Return a shallow copy of resting orders belonging to `agent_id`."""
        orders = self._agent_orders.get(agent_id)
        return dict(orders) if orders else {}

    def submit_order(self, order: Order) -> list[Fill]:
        """Submit a LIMIT (GTC/IOC) or MARKET (IOC) order and return resulting fills."""
        if order.remaining_size <= 0:
            return []
        if order.order_type == "LIMIT" and order.price_ticks <= 0:
            return []
        if order.order_id in self._orders:
            raise ValueError(f"Duplicate order_id in book: {order.order_id}")

        fills, stp_cancelled = self._match_order(order)
        if fills:
            self.fill_ledger.extend(fills)

        should_rest = (
            not stp_cancelled
            and order.remaining_size > 0
            and order.order_type == "LIMIT"
            and order.tif == "GTC"
        )
        if should_rest:
            self._rest_order(order)

        return fills

    def cancel_order(self, order_id: str) -> Order | None:
        """Cancel a specific resting order by ID, returning it if found."""
        order = self._orders.pop(order_id, None)
        if order is None:
            return None

        agent_map = self._agent_orders.get(order.agent_id)
        if agent_map is not None:
            agent_map.pop(order_id, None)
            if not agent_map:
                del self._agent_orders[order.agent_id]

        self._remove_from_level(order)
        return order

    def cancel_all(self, agent_id: str, side: Side | None = None) -> list[Order]:
        """Cancel all resting orders for `agent_id` (optionally filtered by `side`)."""
        agent_map = self._agent_orders.get(agent_id)
        if not agent_map:
            return []

        target_ids = [
            oid for oid, ord_obj in agent_map.items() if side is None or ord_obj.side == side
        ]
        cancelled: list[Order] = []
        for oid in target_ids:
            removed = self.cancel_order(oid)
            if removed is not None:
                cancelled.append(removed)
        return cancelled

    def _match_order(self, incoming: Order) -> tuple[list[Fill], bool]:
        """Match an incoming order against the opposite book side."""
        fills: list[Fill] = []
        stp_cancelled = False
        is_buy = incoming.side == "BUY"

        opp_prices = self._ask_prices if is_buy else self._bid_prices
        opp_book = self._asks if is_buy else self._bids
        opp_sizes = self._ask_sizes if is_buy else self._bid_sizes

        while incoming.remaining_size > 0 and opp_prices:
            best_opp = opp_prices[0] if is_buy else opp_prices[-1]
            if incoming.order_type == "LIMIT":
                if is_buy and incoming.price_ticks < best_opp:
                    break
                if not is_buy and incoming.price_ticks > best_opp:
                    break

            level_q = opp_book[best_opp]
            resting = level_q[0]

            if not self.allow_self_trade and resting.agent_id == incoming.agent_id:
                self.stp_events.append(
                    {
                        "timestamp_ms": incoming.timestamp_ms,
                        "agent_id": incoming.agent_id,
                        "incoming_order_id": incoming.order_id,
                        "resting_order_id": resting.order_id,
                        "price_ticks": best_opp,
                        "cancelled_size": incoming.remaining_size,
                    }
                )
                incoming.remaining_size = 0
                stp_cancelled = True
                break

            exec_size = min(incoming.remaining_size, resting.remaining_size)
            exec_ticks = best_opp
            exec_price = exec_ticks * self.tick_size
            notional = exec_price * exec_size

            incoming.remaining_size -= exec_size
            resting.remaining_size -= exec_size
            opp_sizes[best_opp] -= exec_size

            maker_fee = notional * (self.maker_fee_bps / 10_000.0)
            taker_fee = notional * (self.taker_fee_bps / 10_000.0)

            self._fill_seq += 1
            maker_fill = Fill(
                fill_id=f"F{self._fill_seq:08d}M",
                order_id=resting.order_id,
                agent_id=resting.agent_id,
                counterparty_id=incoming.agent_id,
                side=resting.side,
                price_ticks=exec_ticks,
                price=exec_price,
                size=exec_size,
                timestamp_ms=incoming.timestamp_ms,
                is_maker=True,
                fee=maker_fee,
            )
            taker_fill = Fill(
                fill_id=f"F{self._fill_seq:08d}T",
                order_id=incoming.order_id,
                agent_id=incoming.agent_id,
                counterparty_id=resting.agent_id,
                side=incoming.side,
                price_ticks=exec_ticks,
                price=exec_price,
                size=exec_size,
                timestamp_ms=incoming.timestamp_ms,
                is_maker=False,
                fee=taker_fee,
            )
            fills.append(maker_fill)
            fills.append(taker_fill)

            self.last_trade_price_ticks = exec_ticks
            self.last_trade_size = exec_size
            self.last_trade_side = incoming.side

            if resting.remaining_size == 0:
                level_q.popleft()
                self._orders.pop(resting.order_id, None)
                agent_map = self._agent_orders.get(resting.agent_id)
                if agent_map is not None:
                    agent_map.pop(resting.order_id, None)
                    if not agent_map:
                        del self._agent_orders[resting.agent_id]
                if not level_q:
                    del opp_book[best_opp]
                    del opp_sizes[best_opp]
                    if is_buy:
                        opp_prices.pop(0)
                    else:
                        opp_prices.pop()

        return fills, stp_cancelled

    def _rest_order(self, order: Order) -> None:
        """Insert a remaining GTC limit order at the back of its price-level FIFO queue."""
        is_buy = order.side == "BUY"
        book = self._bids if is_buy else self._asks
        prices = self._bid_prices if is_buy else self._ask_prices
        sizes = self._bid_sizes if is_buy else self._ask_sizes

        if order.price_ticks not in book:
            book[order.price_ticks] = deque()
            sizes[order.price_ticks] = 0
            bisect.insort(prices, order.price_ticks)

        book[order.price_ticks].append(order)
        sizes[order.price_ticks] += order.remaining_size
        self._orders[order.order_id] = order
        self._agent_orders[order.agent_id][order.order_id] = order

    def _remove_from_level(self, order: Order) -> None:
        """Remove a cancelled resting order from its price-level queue and update indices."""
        is_buy = order.side == "BUY"
        book = self._bids if is_buy else self._asks
        prices = self._bid_prices if is_buy else self._ask_prices
        sizes = self._bid_sizes if is_buy else self._ask_sizes

        level_q = book[order.price_ticks]
        level_q.remove(order)
        sizes[order.price_ticks] -= order.remaining_size
        if not level_q:
            del book[order.price_ticks]
            del sizes[order.price_ticks]
            idx = bisect.bisect_left(prices, order.price_ticks)
            if idx < len(prices) and prices[idx] == order.price_ticks:
                prices.pop(idx)

    def verify_invariants(self) -> None:
        """Assert core LOB structural invariants (used in tests and diagnostics)."""
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is not None and ba is not None and bb >= ba:
            raise AssertionError(f"Crossed book invariant violated: best_bid={bb} >= best_ask={ba}")

        for oid, ord_obj in self._orders.items():
            if ord_obj.remaining_size <= 0:
                raise AssertionError(f"Resting order {oid} has non-positive size {ord_obj.remaining_size}")
            if ord_obj.price_ticks <= 0:
                raise AssertionError(f"Resting order {oid} has invalid price_ticks {ord_obj.price_ticks}")

        for price, q in self._bids.items():
            if sum(o.remaining_size for o in q) != self._bid_sizes[price]:
                raise AssertionError(f"Bid size mismatch at {price}")
        for price, q in self._asks.items():
            if sum(o.remaining_size for o in q) != self._ask_sizes[price]:
                raise AssertionError(f"Ask size mismatch at {price}")
