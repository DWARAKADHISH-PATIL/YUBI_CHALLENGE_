"""Unit tests for all five market-making strategies in the registry."""

from __future__ import annotations

import pytest

from src.agents.registry import create_agent, list_strategies
from src.agents.toxicity_aware import ToxicityAwareAgent
from src.sim.config import load_config
from src.sim.models import (
    BookLevel,
    CancelAll,
    Fill,
    FillEvent,
    MarketDataEvent,
    OrderAction,
    PlaceOrder,
    TimerEvent,
)


def _md_event(
    seq: int,
    ts_ms: int,
    tick_size: float,
    bid_ticks: int = 9999,
    ask_ticks: int = 10001,
    bid_size: int = 10,
    ask_size: int = 10,
    *,
    event_type: str = "BOOK_UPDATE",
    last_trade_ticks: int | None = None,
    last_trade_size: int | None = None,
    last_trade_side: str | None = None,
    halted: bool = False,
) -> MarketDataEvent:
    """Build a causal MarketDataEvent snapshot."""
    bids = (
        (BookLevel(bid_ticks, bid_ticks * tick_size, bid_size, 1),)
        if bid_ticks > 0 and bid_size > 0
        else ()
    )
    asks = (
        (BookLevel(ask_ticks, ask_ticks * tick_size, ask_size, 1),)
        if ask_ticks > 0 and ask_size > 0
        else ()
    )
    return MarketDataEvent(
        seq=seq,
        timestamp_ms=ts_ms,
        event_type=event_type,  # type: ignore[arg-type]
        tick_size=tick_size,
        bids=bids,
        asks=asks,
        last_trade_price_ticks=last_trade_ticks,
        last_trade_size=last_trade_size,
        last_trade_side=last_trade_side,  # type: ignore[arg-type]
        halted=halted,
    )


def _extract_placed_quotes(actions: list[OrderAction]) -> tuple[PlaceOrder | None, PlaceOrder | None]:
    """Return the placed BUY and SELL orders from an action batch."""
    buy_ord = next((a for a in actions if isinstance(a, PlaceOrder) and a.side == "BUY"), None)
    sell_ord = next((a for a in actions if isinstance(a, PlaceOrder) and a.side == "SELL"), None)
    return buy_ord, sell_ord


@pytest.mark.parametrize("strategy_name", list_strategies())
def test_all_strategies_causal_quotes_and_halt_cancel_all(strategy_name: str) -> None:
    """Verify every strategy quotes valid non-crossed markets, cancels on HALT, and resets cleanly."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])
    agent = create_agent(strategy_name, config=cfg)
    agent.reset(seed=1, config=cfg)

    actions = agent.on_market_data(_md_event(1, 0, tick))
    buy_ord, sell_ord = _extract_placed_quotes(actions)
    assert buy_ord is not None and sell_ord is not None
    assert 0 < buy_ord.price_ticks < sell_ord.price_ticks

    # HALT must trigger CancelAll once and suppress timer/subsequent halt actions.
    halt_actions = agent.on_market_data(_md_event(2, 100, tick, event_type="HALT", halted=True))
    assert halt_actions == [CancelAll()]
    assert agent.on_market_data(_md_event(3, 150, tick, halted=True)) == []
    assert agent.on_timer(TimerEvent(seq=4, timestamp_ms=200)) == []

    # RESUME restores quoting.
    resume_actions = agent.on_market_data(_md_event(5, 300, tick, event_type="RESUME", halted=False))
    r_buy, r_sell = _extract_placed_quotes(resume_actions)
    assert r_buy is not None and r_sell is not None
    assert r_buy.price_ticks < r_sell.price_ticks

    agent.reset(seed=2, config=cfg)
    assert agent.inventory == 0
    assert agent.cash == 0.0
    assert agent.last_toxicity_signal is None


def test_fixed_spread_suppresses_side_at_max_inventory() -> None:
    """Verify fixed_spread stops quoting the side that would breach max_inventory."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])
    max_inv = int(cfg["risk_limits"]["max_inventory"])
    agent = create_agent("fixed_spread", config=cfg)
    agent.reset(seed=1, config=cfg)
    agent.inventory = max_inv

    actions = agent.on_market_data(_md_event(1, 0, tick))
    buy_ord, sell_ord = _extract_placed_quotes(actions)
    assert buy_ord is None
    assert sell_ord is not None


@pytest.mark.parametrize(
    "strategy_name",
    ["inventory_skew", "avellaneda_stoikov", "toxicity_aware"],
)
def test_inventory_skew_direction(strategy_name: str) -> None:
    """Verify positive inventory shifts quotes down and negative inventory shifts quotes up."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])

    def run_with_inventory(inv: int) -> tuple[int, int]:
        agent = create_agent(strategy_name, config=cfg)
        agent.reset(seed=1, config=cfg)
        # Warm up volatility estimator with a large move and wide BBO so spread > min_half_spread.
        agent.on_market_data(_md_event(1, 0, tick, bid_ticks=9980, ask_ticks=10020))
        agent.on_market_data(_md_event(2, 200, tick, bid_ticks=10040, ask_ticks=10080))
        agent.inventory = inv
        actions = agent.on_market_data(_md_event(3, 500, tick, bid_ticks=9980, ask_ticks=10020))
        buy_ord, sell_ord = _extract_placed_quotes(actions)
        assert buy_ord is not None and sell_ord is not None
        return buy_ord.price_ticks, sell_ord.price_ticks

    flat_bid, flat_ask = run_with_inventory(0)
    long_bid, long_ask = run_with_inventory(40)
    short_bid, short_ask = run_with_inventory(-40)

    assert long_bid <= flat_bid and long_ask <= flat_ask
    assert (long_bid + long_ask) < (flat_bid + flat_ask)
    assert short_bid >= flat_bid and short_ask >= flat_ask
    assert (short_bid + short_ask) > (flat_bid + flat_ask)


def test_toxicity_aware_widens_above_threshold_and_set_threshold() -> None:
    """Verify ToxicityAwareAgent widens spreads/reduces size above threshold and validates setter."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])

    def build_and_feed_toxic(threshold: float) -> ToxicityAwareAgent:
        agent = create_agent("toxicity_aware", config=cfg)
        assert isinstance(agent, ToxicityAwareAgent)
        agent.reset(seed=5, config=cfg)
        agent.set_toxicity_threshold(threshold)

        # Initial balanced snapshot.
        agent.on_market_data(
            _md_event(1, 0, tick, bid_ticks=9990, ask_ticks=10010, bid_size=10, ask_size=10)
        )
        # Burst of one-sided buy trades + bid/ask depth depletion -> high VPIN and OFI.
        ts = 100
        for seq in range(2, 10):
            agent.on_market_data(
                _md_event(
                    seq,
                    ts,
                    tick,
                    bid_ticks=9991,
                    ask_ticks=10012,
                    bid_size=25,
                    ask_size=2,
                    event_type="TRADE",
                    last_trade_ticks=10012,
                    last_trade_size=15,
                    last_trade_side="BUY",
                )
            )
            ts += 150
        return agent

    agent_low_thresh = build_and_feed_toxic(0.10)
    agent_high_thresh = build_and_feed_toxic(0.99)

    assert agent_low_thresh.last_toxicity_signal is not None
    assert 0.0 <= agent_low_thresh.last_toxicity_signal <= 1.0
    assert agent_low_thresh.last_toxicity_signal > 0.10

    wide_buy = agent_low_thresh._active_bid
    wide_sell = agent_low_thresh._active_ask
    base_buy = agent_high_thresh._active_bid
    base_sell = agent_high_thresh._active_ask
    assert wide_buy is not None and wide_sell is not None
    assert base_buy is not None and base_sell is not None

    wide_spread = wide_sell[0] - wide_buy[0]
    base_spread = base_sell[0] - base_buy[0]
    assert wide_spread > base_spread
    assert wide_buy[1] <= base_buy[1]
    assert wide_sell[1] <= base_sell[1]

    with pytest.raises(ValueError):
        agent_low_thresh.set_toxicity_threshold(-0.01)
    with pytest.raises(ValueError):
        agent_low_thresh.set_toxicity_threshold(1.01)

    # Verify on_fill updates inventory/cash and active quote tracking cleanly.
    fill = Fill("f1", "o1", agent_low_thresh.agent_id, "n1", "BUY", 9999, 99.99, 1, 2000, True)
    agent_low_thresh.on_fill(FillEvent(seq=99, timestamp_ms=2000, fill=fill))
    assert agent_low_thresh.inventory == 1
    assert agent_low_thresh.cash == pytest.approx(-99.99)
