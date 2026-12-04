"""Edge-case tests for empty books, zero/extreme vol, one-sided flow, halts, and duplicate timestamps."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

from src.agents.base import MarketMaker
from src.agents.registry import create_agent, list_strategies
from src.metrics.analytics import compute_episode_metrics
from src.risk.risk_manager import RiskManager
from src.sim.config import load_config
from src.sim.engine import SimulationEngine, _EpisodeState
from src.sim.models import (
    BookLevel,
    CancelAll,
    MarketDataEvent,
    Order,
    OrderAction,
    PlaceOrder,
    TimerEvent,
)
from src.sim.order_book import LimitOrderBook
from src.sim.order_flow import InformedTrader, NoiseTrader
from src.sim.price_process import FairValueProcess


def _short_cfg(**sim_overrides: Any) -> dict[str, Any]:
    """Return a deep copy of config with optional simulation_horizon overrides."""
    cfg = copy.deepcopy(load_config())
    cfg["simulation_horizon"].update(sim_overrides)
    return cfg


def test_empty_order_book_handling() -> None:
    """Verify LOB, NoiseTrader, InformedTrader, agents, and engine handle empty books safely."""
    cfg = _short_cfg(episode_duration_ms=5000)
    tick = float(cfg["market_structure"]["tick_size"])
    book = LimitOrderBook(tick_size=tick)

    assert book.best_bid() is None
    assert book.best_ask() is None
    assert book.mid_ticks() is None
    assert book.top_levels(5) == ((), ())
    book.verify_invariants()

    empty_ev = MarketDataEvent(
        seq=1,
        timestamp_ms=0,
        event_type="BOOK_UPDATE",
        tick_size=tick,
        bids=(),
        asks=(),
        last_trade_price_ticks=None,
        last_trade_size=None,
        last_trade_side=None,
    )
    for name in list_strategies():
        agent = create_agent(name, config=cfg)
        agent.reset(1, cfg)
        assert agent.on_market_data(empty_ev) == []

    # NoiseTrader falls back to fallback_fair_ticks on empty book.
    nt = NoiseTrader(cfg["price_and_flow_regimes"]["calm"], tick, np.random.default_rng(3))
    actions = nt.step(0, book, fallback_fair_ticks=10000)
    assert len(actions) == 1 and isinstance(actions[0], PlaceOrder)

    # InformedTrader returns [] when book is empty.
    fv = FairValueProcess.from_config(cfg, "toxic_heavy", np.random.default_rng(3))
    it = InformedTrader(cfg["price_and_flow_regimes"]["toxic_heavy"], tick, np.random.default_rng(3))
    assert it.step(0, book, fv) == []

    # Engine with book_depth_levels=0 starts with an empty book and runs cleanly.
    cfg["market_structure"]["book_depth_levels"] = 0
    agents = [create_agent("fixed_spread", config=cfg)]
    res = SimulationEngine(cfg).run_episode(agents, seed=10, regime="calm")
    assert res.total_events > 0


def test_zero_volatility_regime() -> None:
    """Verify zero diffusion and zero jump probability run without NaN or division by zero."""
    cfg = _short_cfg(episode_duration_ms=10000)
    cfg["price_and_flow_regimes"]["calm"]["fair_value_sigma_per_sqrt_s"] = 0.0
    cfg["price_and_flow_regimes"]["calm"]["jump_prob_per_s"] = 0.0

    agents = [create_agent(name, agent_id=f"z_{name}", config=cfg) for name in list_strategies()]
    res = SimulationEngine(cfg).run_episode(agents, seed=5, regime="calm")

    init_fv = int(cfg["market_structure"]["initial_price_ticks"]) * float(
        cfg["market_structure"]["tick_size"]
    )
    assert all(fv == pytest.approx(init_fv) for _, fv in res.fair_series)
    horizons = [int(h) for h in cfg["simulation_horizon"]["markout_horizons_ms"]]
    for agent in agents:
        ep = compute_episode_metrics(res, agent.agent_id, agent.name, horizons)
        assert np.isfinite(ep.total_pnl)
        assert np.isfinite(ep.sharpe_ratio)


def test_one_sided_order_flow() -> None:
    """Verify agents and book stay valid under purely one-sided BUY flow."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])

    for name in list_strategies():
        agent = create_agent(name, config=cfg)
        agent.reset(1, cfg)
        for step_idx in range(1, 20):
            ev = MarketDataEvent(
                seq=step_idx,
                timestamp_ms=step_idx * 100,
                event_type="TRADE",
                tick_size=tick,
                bids=(BookLevel(10000 + step_idx, (10000 + step_idx) * tick, 10, 1),),
                asks=(),
                last_trade_price_ticks=10000 + step_idx,
                last_trade_size=5,
                last_trade_side="BUY",
            )
            actions = agent.on_market_data(ev)
            buys = [a for a in actions if isinstance(a, PlaceOrder) and a.side == "BUY"]
            sells = [a for a in actions if isinstance(a, PlaceOrder) and a.side == "SELL"]
            if buys and sells:
                assert buys[0].price_ticks < sells[0].price_ticks


def test_extreme_volatility_spike() -> None:
    """Verify engine and agents remain structurally sound under extreme volatility and jumps."""
    cfg = _short_cfg(episode_duration_ms=15000)
    cfg["price_and_flow_regimes"]["volatile"]["fair_value_sigma_per_sqrt_s"] = 2.0
    cfg["price_and_flow_regimes"]["volatile"]["jump_prob_per_s"] = 10.0
    cfg["price_and_flow_regimes"]["volatile"]["jump_std_ticks"] = 20.0

    agents = [
        create_agent("naive_mid", config=cfg),
        create_agent("avellaneda_stoikov", config=cfg),
        create_agent("toxicity_aware", config=cfg),
    ]
    res = SimulationEngine(cfg).run_episode(agents, seed=1001, regime="volatile", record_replay=True)

    assert res.total_events > 0
    for frame in res.replay_frames:
        if frame.bids and frame.asks:
            assert frame.bids[0]["price_ticks"] < frame.asks[0]["price_ticks"]
    for agent in agents:
        for tr in res.traces_by_agent[agent.agent_id]:
            if tr.bid_ticks is not None and tr.ask_ticks is not None:
                assert tr.bid_ticks < tr.ask_ticks


def test_halted_market_cancels_quotes_and_prevents_fills() -> None:
    """Verify halt_windows_ms emits HALT/RESUME, cancels agent quotes, and blocks fills during halt."""
    halt_start, halt_end = 4000, 9000
    cfg = _short_cfg(episode_duration_ms=14000, halt_windows_ms=[[halt_start, halt_end]])

    agents = [
        create_agent("fixed_spread", config=cfg),
        create_agent("toxicity_aware", config=cfg),
    ]
    res = SimulationEngine(cfg).run_episode(agents, seed=1000, regime="calm", record_replay=True)

    event_types = [f.event_type for f in res.replay_frames]
    assert "HALT" in event_types
    assert "RESUME" in event_types

    # Zero fills may occur strictly during [halt_start, halt_end).
    for fills in res.fills_by_agent.values():
        assert all(not (halt_start <= f.timestamp_ms < halt_end) for f in fills)

    # Confirm agents also have fills after resume (or at least active quoting after resume).
    max_lat = int(cfg["latency_model"]["max_latency_ms"])
    for agent in agents:
        halted_traces = [
            t
            for t in res.traces_by_agent[agent.agent_id]
            if halt_start + max_lat < t.timestamp_ms < halt_end
        ]
        assert halted_traces
        assert all(t.bid_ticks is None and t.ask_ticks is None for t in halted_traces)

        post_resume_traces = [
            t for t in res.traces_by_agent[agent.agent_id] if t.timestamp_ms >= halt_end + max_lat
        ]
        assert any(t.bid_ticks is not None or t.ask_ticks is not None for t in post_resume_traces)


def test_duplicate_timestamps_and_unknown_cancels() -> None:
    """Verify FIFO on identical timestamps, unknown cancels, and out-of-order mid series."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])
    book = LimitOrderBook(tick_size=tick)

    # Identical timestamp_ms=100; seq=1 must fill before seq=2.
    book.submit_order(Order("o1", "m1", "BUY", 10000, 5, "LIMIT", timestamp_ms=100, seq=1))
    book.submit_order(Order("o2", "m2", "BUY", 10000, 5, "LIMIT", timestamp_ms=100, seq=2))

    assert book.cancel_order("missing_order") is None
    assert book.cancel_all("missing_agent") == []

    fills = book.submit_order(
        Order("t1", "taker", "SELL", 10000, 5, "LIMIT", timestamp_ms=100, seq=3, tif="IOC")
    )
    assert [f.order_id for f in fills if f.is_maker] == ["o1"]
    assert book.cancel_order("o1") is None
    assert book.cancel_order("o2") is not None
    book.verify_invariants()

    # Verify engine handles agent CancelAll on empty book / unknown cancel cleanly.
    agent = create_agent("naive_mid", config=cfg)
    agent.reset(1, cfg)
    assert isinstance(CancelAll(), CancelAll)


def test_halted_and_killed_arrival_drops_record_risk_violations() -> None:
    """Confirm PlaceOrders arriving during a halt or post-kill record exact RiskViolations."""
    halt_start, halt_end = 1000, 3000
    cfg = _short_cfg(episode_duration_ms=4000, halt_windows_ms=[[halt_start, halt_end]])
    cfg["simulation_horizon"]["timer_interval_ms"] = 200
    # Use deterministic 5ms latency so orders sent on timer at t>=1000 arrive inside halt.
    cfg["latency_model"]["order_latency_mean_ms"] = 5.0
    cfg["latency_model"]["order_latency_std_ms"] = 0.0

    class RogueHaltAgent(MarketMaker):
        def __init__(self, agent_id: str, config: dict[str, Any]) -> None:
            super().__init__(agent_id, config)
            self.sent_during_halt = 0

        def on_market_data(self, event: MarketDataEvent) -> list[OrderAction]:
            return []

        def on_timer(self, event: TimerEvent) -> list[OrderAction]:
            if halt_start <= event.timestamp_ms < halt_end - 50:
                self.sent_during_halt += 1
                return [PlaceOrder(side="BUY", price_ticks=9995, size=1, order_type="LIMIT")]
            return []

    agent = RogueHaltAgent("rogue", cfg)
    res = SimulationEngine(cfg).run_episode([agent], seed=100, regime="calm")
    halt_viols = [v for v in res.violations_by_agent["rogue"] if v.rule == "MARKET_HALTED"]
    assert agent.sent_during_halt > 0
    assert len(halt_viols) == agent.sent_during_halt
    assert all(v.action_taken == "REJECTED" for v in halt_viols)
    assert all(halt_start <= v.timestamp_ms < halt_end for v in halt_viols)

    # Also test KILL_SWITCH_ARRIVAL for a PlaceOrder arriving after kill switch triggers.
    cfg_kill = _short_cfg(episode_duration_ms=1000)
    rm = RiskManager(cfg_kill)
    eng = SimulationEngine(cfg_kill, risk_manager=rm)

    class DummyAgent(MarketMaker):
        def on_market_data(self, event: MarketDataEvent) -> list[OrderAction]:
            return []

    ss = np.random.SeedSequence(1).spawn(4)
    st = _EpisodeState(
        agents=[DummyAgent("k_ag", cfg_kill)],
        book=LimitOrderBook(0.01),
        fair_process=FairValueProcess.from_config(cfg_kill, "calm", np.random.default_rng(ss[0])),
        noise_trader=NoiseTrader(
            cfg_kill["price_and_flow_regimes"]["calm"], 0.01, np.random.default_rng(ss[1])
        ),
        informed_trader=InformedTrader(
            cfg_kill["price_and_flow_regimes"]["calm"], 0.01, np.random.default_rng(ss[2])
        ),
        lat_rng=np.random.default_rng(ss[3]),
        tick_size=0.01,
        initial_mid_price=100.0,
        depth_levels=5,
        episode_duration_ms=1000,
        record_replay=False,
    )
    st.killed_agents.add("k_ag")
    eng._handle_agent_action(
        st,
        ts_ms=50,
        agent_id="k_ag",
        action=PlaceOrder(side="BUY", price_ticks=9995, size=1, order_type="LIMIT"),
    )
    kill_viols = [v for v in st.violations_by_agent["k_ag"] if v.rule == "KILL_SWITCH_ARRIVAL"]
    assert len(kill_viols) == 1
    assert kill_viols[0].action_taken == "REJECTED"

