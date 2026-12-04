"""Property-based tests for LimitOrderBook matching invariants and volume conservation."""

from __future__ import annotations

from typing import Literal

from hypothesis import given, settings
from hypothesis import strategies as st

from src.sim.config import load_config
from src.sim.models import Order, OrderType, Side, TimeInForce
from src.sim.order_book import LimitOrderBook

AGENTS = ("agent_0", "agent_1", "agent_2", "agent_3")
OpKind = Literal["LIMIT_GTC", "LIMIT_IOC", "MARKET", "CANCEL"]
OP_KINDS: tuple[OpKind, ...] = ("LIMIT_GTC", "LIMIT_IOC", "MARKET", "CANCEL")
TICK_SIZE = float(load_config()["market_structure"]["tick_size"])


@st.composite
def _order_ops(draw: st.DrawFn) -> list[tuple[OpKind, str, Side, int, int, int]]:
    """Generate a random sequence of order-book operations across multiple agents."""
    n_ops = draw(st.integers(min_value=10, max_value=80))
    ops: list[tuple[OpKind, str, Side, int, int, int]] = []
    for _ in range(n_ops):
        kind: OpKind = draw(st.sampled_from(OP_KINDS))
        agent = draw(st.sampled_from(AGENTS))
        side: Side = draw(st.sampled_from(["BUY", "SELL"]))
        price_ticks = draw(st.integers(min_value=9995, max_value=10005))
        size = draw(st.integers(min_value=1, max_value=20))
        cancel_idx = draw(st.integers(min_value=0, max_value=1000))
        ops.append((kind, agent, side, price_ticks, size, cancel_idx))
    return ops


@settings(max_examples=100, deadline=None)
@given(ops=_order_ops())
def test_lob_property_invariants_and_volume_conservation(
    ops: list[tuple[OpKind, str, Side, int, int, int]],
) -> None:
    """Assert LOB invariants, volume conservation, non-negative sizes, and STP across random ops."""
    book = LimitOrderBook(tick_size=TICK_SIZE, allow_self_trade=False)

    placed_volume = 0
    filled_volume = 0
    cancelled_volume = 0
    resting_ids: list[str] = []

    for step_idx, (kind, agent, side, price_ticks, size, cancel_idx) in enumerate(ops, start=1):
        if kind == "CANCEL":
            if resting_ids:
                oid = resting_ids.pop(cancel_idx % len(resting_ids))
                removed = book.cancel_order(oid)
                if removed is not None:
                    cancelled_volume += removed.remaining_size
            book.verify_invariants()
            continue

        order_type: OrderType = "MARKET" if kind == "MARKET" else "LIMIT"
        tif: TimeInForce = "GTC" if kind == "LIMIT_GTC" else "IOC"
        order = Order(
            order_id=f"ord_{step_idx}",
            agent_id=agent,
            side=side,
            price_ticks=price_ticks,
            size=size,
            order_type=order_type,
            timestamp_ms=step_idx,
            seq=step_idx,
            tif=tif,
        )

        stp_before = len(book.stp_events)
        placed_volume += size
        fills = book.submit_order(order)

        # Every match emits a maker/taker pair consuming volume from both orders; no self-trades.
        for fill in fills:
            assert fill.agent_id != fill.counterparty_id
            assert fill.size > 0
            filled_volume += fill.size

        # Account for any unexecuted remainder that did not rest on the book.
        if order.order_id in book._orders:
            resting_ids.append(order.order_id)
        else:
            executed_on_incoming = sum(f.size for f in fills if not f.is_maker)
            if len(book.stp_events) > stp_before:
                # STP zeroed incoming.remaining_size after partial fills; cancelled_size holds the rest.
                cancelled_volume += int(book.stp_events[-1]["cancelled_size"])
            else:
                # IOC or MARKET unexecuted remainder expired immediately.
                cancelled_volume += size - executed_on_incoming

        book.verify_invariants()

        bb = book.best_bid()
        ba = book.best_ask()
        if bb is not None and ba is not None:
            assert bb < ba

        resting_volume = sum(o.remaining_size for o in book._orders.values())
        assert placed_volume == resting_volume + filled_volume + cancelled_volume
