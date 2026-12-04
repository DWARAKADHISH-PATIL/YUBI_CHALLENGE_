"""Unit tests for the LimitOrderBook matching engine."""

from __future__ import annotations

from typing import Any

import pytest

from src.sim.config import load_config
from src.sim.models import Order, OrderType, Side, TimeInForce
from src.sim.order_book import LimitOrderBook


def _make_book(
    config: dict[str, Any],
    allow_self_trade: bool | None = None,
) -> LimitOrderBook:
    """Create a LimitOrderBook configured from assumptions.yaml."""
    mkt = config["market_structure"]
    fees = config["matching_and_fees"]
    risk = config["risk_limits"]
    stp = bool(risk["allow_self_trade"]) if allow_self_trade is None else allow_self_trade
    return LimitOrderBook(
        tick_size=float(mkt["tick_size"]),
        maker_fee_bps=float(fees["maker_fee_bps"]),
        taker_fee_bps=float(fees["taker_fee_bps"]),
        allow_self_trade=stp,
    )


def _order(
    oid: str,
    agent: str,
    side: Side,
    price_ticks: int,
    size: int,
    *,
    order_type: OrderType = "LIMIT",
    tif: TimeInForce = "GTC",
    ts_ms: int = 10,
    seq: int = 1,
) -> Order:
    """Construct an Order with concise defaults."""
    return Order(
        order_id=oid,
        agent_id=agent,
        side=side,
        price_ticks=price_ticks,
        size=size,
        order_type=order_type,
        timestamp_ms=ts_ms,
        seq=seq,
        tif=tif,
    )


def test_fifo_price_time_priority() -> None:
    """Verify better prices match first and equal prices match in FIFO arrival order."""
    cfg = load_config()
    book = _make_book(cfg)

    book.submit_order(_order("a1", "maker_1", "SELL", 10002, 5, ts_ms=1, seq=1))
    book.submit_order(_order("a2", "maker_2", "SELL", 10001, 4, ts_ms=2, seq=2))
    book.submit_order(_order("a3", "maker_3", "SELL", 10001, 6, ts_ms=3, seq=3))

    fills = book.submit_order(_order("b1", "taker_1", "BUY", 10002, 12, ts_ms=4, seq=4))
    maker_fills = [f for f in fills if f.is_maker]
    assert [(f.order_id, f.price_ticks, f.size) for f in maker_fills] == [
        ("a2", 10001, 4),
        ("a3", 10001, 6),
        ("a1", 10002, 2),
    ]
    assert book.best_ask() == 10002
    _, asks = book.top_levels(5)
    assert asks[0].total_size == 3
    book.verify_invariants()


def test_partial_fills_and_level_accounting() -> None:
    """Verify partial fills decrement resting order size and aggregated level volume."""
    cfg = load_config()
    book = _make_book(cfg)

    resting = _order("b1", "maker_1", "BUY", 10000, 10, ts_ms=1, seq=1)
    book.submit_order(resting)

    fills = book.submit_order(_order("s1", "taker_1", "SELL", 10000, 3, ts_ms=2, seq=2))
    assert len(fills) == 2
    assert fills[0].is_maker and fills[0].size == 3 and fills[0].price_ticks == 10000
    assert not fills[1].is_maker and fills[1].size == 3
    assert resting.remaining_size == 7

    bids, _ = book.top_levels(5)
    assert len(bids) == 1
    assert bids[0].total_size == 7
    assert bids[0].order_count == 1
    book.verify_invariants()


def test_multi_level_sweep_both_sides() -> None:
    """Verify sweeping multiple price levels clears exhausted levels and updates BBO."""
    cfg = load_config()
    book = _make_book(cfg)

    book.submit_order(_order("b1", "m1", "BUY", 10000, 5, ts_ms=1, seq=1))
    book.submit_order(_order("b2", "m2", "BUY", 9999, 5, ts_ms=2, seq=2))
    book.submit_order(_order("b3", "m3", "BUY", 9998, 5, ts_ms=3, seq=3))

    fills = book.submit_order(_order("s1", "t1", "SELL", 9999, 12, ts_ms=4, seq=4))
    maker_fills = [f for f in fills if f.is_maker]
    assert [(f.order_id, f.price_ticks, f.size) for f in maker_fills] == [
        ("b1", 10000, 5),
        ("b2", 9999, 5),
    ]
    # Remaining 2 shares rest on the ask at 9999.
    assert book.best_bid() == 9998
    assert book.best_ask() == 9999
    _, asks = book.top_levels(5)
    assert asks[0].total_size == 2
    book.verify_invariants()


def test_ioc_remainder_cancelled() -> None:
    """Verify LIMIT IOC orders fill available liquidity and discard unexecuted remainder."""
    cfg = load_config()
    book = _make_book(cfg)

    book.submit_order(_order("s1", "m1", "SELL", 10001, 4, ts_ms=1, seq=1))
    ioc = _order("b_ioc", "t1", "BUY", 10001, 10, order_type="LIMIT", tif="IOC", ts_ms=2, seq=2)
    fills = book.submit_order(ioc)

    assert sum(f.size for f in fills if f.is_maker) == 4
    assert book.best_ask() is None
    assert book.best_bid() is None
    assert book.resting_orders_for("t1") == {}
    book.verify_invariants()


def test_market_orders_sweep_and_never_rest() -> None:
    """Verify MARKET orders sweep all opposite levels without resting residual volume."""
    cfg = load_config()
    book = _make_book(cfg)

    book.submit_order(_order("s1", "m1", "SELL", 10001, 3, ts_ms=1, seq=1))
    book.submit_order(_order("s2", "m2", "SELL", 10005, 4, ts_ms=2, seq=2))

    mkt = _order("b_mkt", "t1", "BUY", 1, 12, order_type="MARKET", tif="IOC", ts_ms=3, seq=3)
    fills = book.submit_order(mkt)
    maker_fills = [f for f in fills if f.is_maker]

    assert [(f.price_ticks, f.size) for f in maker_fills] == [(10001, 3), (10005, 4)]
    assert book.best_ask() is None
    assert book.best_bid() is None
    assert book.resting_orders_for("t1") == {}
    book.verify_invariants()


def test_cancel_order_and_cancel_all() -> None:
    """Verify cancel_order and cancel_all selectively remove resting orders and empty levels."""
    cfg = load_config()
    book = _make_book(cfg)

    book.submit_order(_order("a_b1", "agent_a", "BUY", 9999, 5, seq=1))
    book.submit_order(_order("a_b2", "agent_a", "BUY", 9998, 7, seq=2))
    book.submit_order(_order("a_s1", "agent_a", "SELL", 10002, 4, seq=3))
    book.submit_order(_order("b_b1", "agent_b", "BUY", 9999, 6, seq=4))

    removed = book.cancel_order("a_b2")
    assert removed is not None and removed.order_id == "a_b2"
    assert book.cancel_order("a_b2") is None
    assert book.cancel_order("unknown_id") is None

    cancelled_buys = book.cancel_all("agent_a", side="BUY")
    assert [o.order_id for o in cancelled_buys] == ["a_b1"]
    assert set(book.resting_orders_for("agent_a").keys()) == {"a_s1"}
    assert set(book.resting_orders_for("agent_b").keys()) == {"b_b1"}

    cancelled_rest = book.cancel_all("agent_a")
    assert [o.order_id for o in cancelled_rest] == ["a_s1"]
    assert book.resting_orders_for("agent_a") == {}
    assert book.best_bid() == 9999
    assert book.best_ask() is None
    book.verify_invariants()


def test_self_trade_prevention_cancel_newest() -> None:
    """Verify allow_self_trade=False prevents self-matching and cancels incoming remainder."""
    cfg = load_config()
    book = _make_book(cfg, allow_self_trade=False)

    book.submit_order(_order("s_ext", "other", "SELL", 10001, 3, ts_ms=1, seq=1))
    book.submit_order(_order("s_self", "mm_1", "SELL", 10002, 5, ts_ms=2, seq=2))

    # Incoming BUY from mm_1 fills external order at 10001, then hits own 10002 -> STP cancels.
    incoming = _order("b_self", "mm_1", "BUY", 10003, 10, ts_ms=3, seq=3)
    fills = book.submit_order(incoming)

    assert len(fills) == 2
    assert all(f.agent_id != f.counterparty_id for f in fills)
    assert len(book.stp_events) == 1
    assert book.stp_events[0]["agent_id"] == "mm_1"
    assert book.stp_events[0]["cancelled_size"] == 7
    assert "s_self" in book.resting_orders_for("mm_1")
    assert "b_self" not in book.resting_orders_for("mm_1")
    book.verify_invariants()


def test_book_validation_and_fee_calculation() -> None:
    """Verify input validation errors and maker/taker fee sign conventions."""
    with pytest.raises(ValueError):
        LimitOrderBook(tick_size=0.0)

    cfg = load_config(sensitivity="maker_rebate_taker_fee")
    book = _make_book(cfg)

    o1 = _order("o1", "maker", "SELL", 10000, 10, seq=1)
    book.submit_order(o1)
    with pytest.raises(ValueError):
        book.submit_order(_order("o1", "maker", "BUY", 9999, 5, seq=2))

    assert book.submit_order(_order("z1", "t", "BUY", 10000, 0, seq=3)) == []
    assert book.submit_order(_order("neg_p", "t", "BUY", 0, 5, seq=4)) == []

    fills = book.submit_order(_order("t1", "taker", "BUY", 10000, 5, seq=5))
    maker_fill, taker_fill = fills
    notional = 10000 * float(cfg["market_structure"]["tick_size"]) * 5
    expected_maker_fee = notional * (float(cfg["matching_and_fees"]["maker_fee_bps"]) / 10_000.0)
    expected_taker_fee = notional * (float(cfg["matching_and_fees"]["taker_fee_bps"]) / 10_000.0)
    assert maker_fill.fee == pytest.approx(expected_maker_fee)
    assert taker_fill.fee == pytest.approx(expected_taker_fee)
    book.verify_invariants()
