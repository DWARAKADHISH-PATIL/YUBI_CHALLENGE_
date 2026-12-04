"""Simulation-wide structural, risk, PnL, determinism, and causality invariant tests."""

from __future__ import annotations

import copy
import inspect
from typing import Any

import numpy as np
import pytest

from src.agents.base import MarketMaker
from src.agents.registry import create_agent, list_strategies
from src.agents.toxicity_aware import ToxicityAwareAgent
from src.risk.risk_manager import reconcile_pnl
from src.sim.config import load_config
from src.sim.engine import SimulationEngine
from src.sim.models import FillEvent, MarketDataEvent, OrderAction, TimerEvent
from src.sim.price_process import FairValueProcess


def _assert_result_invariants(
    result: Any,
    max_inventory: int,
    kill_switch_inventory: int,
) -> None:
    """Assert core simulation invariants on a completed SimulationResult."""
    final_mark = float(result.extra["final_mark_price"])
    final_summary = result.extra["final_summary"]

    for agent_id in result.agent_ids:
        fills = result.fills_by_agent[agent_id]
        traces = result.traces_by_agent[agent_id]
        killed = bool(final_summary[agent_id]["killed"])

        # 1. No self-trades anywhere in fill ledger.
        for fill in fills:
            assert fill.agent_id != fill.counterparty_id

        # 2. Quotes never cross and inventory never breaches kill_switch_inventory without triggering it.
        kill_timestamps = [
            int(ev["timestamp_ms"])
            for ev in result.kill_switch_events
            if ev["agent_id"] == agent_id
        ]
        first_kill_ts = min(kill_timestamps) if kill_timestamps else None
        for tr in traces:
            if tr.bid_ticks is not None and tr.ask_ticks is not None:
                assert tr.bid_ticks < tr.ask_ticks
            if not killed:
                assert abs(tr.inventory) <= kill_switch_inventory
            elif first_kill_ts is not None and tr.timestamp_ms < first_kill_ts:
                assert abs(tr.inventory) <= kill_switch_inventory
        if not killed and result.regime in ("calm", "no_informed"):
            assert all(abs(tr.inventory) <= max_inventory for tr in traces)

        # 3. Exact PnL and inventory reconciliation.
        inv, cash, mtm = reconcile_pnl(fills, final_mark)
        summary = final_summary[agent_id]
        assert summary["inventory"] == inv
        assert summary["cash"] == pytest.approx(cash, abs=1e-6)
        assert summary["mtm_pnl"] == pytest.approx(cash + inv * final_mark, abs=1e-6)
        assert summary["mtm_pnl"] == pytest.approx(mtm, abs=1e-6)

    # 4. Replay frames never show negative sizes or crossed BBO.
    for frame in result.replay_frames:
        for lvl in frame.bids:
            assert lvl["total_size"] > 0
            assert lvl["order_count"] > 0
        for lvl in frame.asks:
            assert lvl["total_size"] > 0
            assert lvl["order_count"] > 0
        if frame.bids and frame.asks:
            assert frame.bids[0]["price_ticks"] < frame.asks[0]["price_ticks"]
        if frame.agent_bid_ticks is not None and frame.agent_ask_ticks is not None:
            assert frame.agent_bid_ticks < frame.agent_ask_ticks


@pytest.mark.parametrize("regime", ["calm", "volatile", "toxic_heavy", "no_informed"])
def test_multi_agent_invariants_across_all_regimes(regime: str) -> None:
    """Verify quote, inventory, STP, book, and PnL invariants across all regimes."""
    cfg = load_config()
    max_inv = int(cfg["risk_limits"]["max_inventory"])
    kill_inv = int(cfg["risk_limits"]["kill_switch_inventory"])
    seed = int(cfg["splits_and_evaluation"]["sample_run_seed"])

    agents = [create_agent(name, agent_id=f"mm_{name}", config=cfg) for name in list_strategies()]
    engine = SimulationEngine(cfg)
    result = engine.run_episode(agents, seed=seed, regime=regime, record_replay=True)

    assert result.total_events > 0
    _assert_result_invariants(result, max_inv, kill_inv)

    if regime == "no_informed":
        for fills in result.fills_by_agent.values():
            assert all("informed" not in f.counterparty_id for f in fills)


def test_pnl_reconciles_under_nonzero_fees() -> None:
    """Verify exact cash + inventory * final_mid == mtm_pnl with maker rebates and taker fees."""
    cfg = load_config(sensitivity="maker_rebate_taker_fee")
    max_inv = int(cfg["risk_limits"]["max_inventory"])
    kill_inv = int(cfg["risk_limits"]["kill_switch_inventory"])
    seed = int(cfg["splits_and_evaluation"]["sample_run_seed"])

    agents = [
        create_agent("fixed_spread", config=cfg),
        create_agent("toxicity_aware", config=cfg),
    ]
    result = SimulationEngine(cfg).run_episode(
        agents, seed=seed, regime="volatile", sensitivity="maker_rebate_taker_fee", record_replay=True
    )
    _assert_result_invariants(result, max_inv, kill_inv)


def test_deterministic_replay_under_fixed_seed() -> None:
    """Verify two independent episodes with identical seed and config match byte-for-byte."""
    cfg = load_config()
    seed = int(cfg["splits_and_evaluation"]["sample_run_seed"])
    regime = str(cfg["splits_and_evaluation"]["sample_run_regime"])

    def run_once() -> Any:
        agents = [create_agent(name, agent_id=f"a_{name}", config=cfg) for name in list_strategies()]
        return SimulationEngine(copy.deepcopy(cfg)).run_episode(agents, seed=seed, regime=regime)

    res1 = run_once()
    res2 = run_once()

    assert res1.config_hash == res2.config_hash
    assert res1.total_events == res2.total_events
    assert res1.mid_series == res2.mid_series
    assert res1.fair_series == res2.fair_series
    assert res1.fills_by_agent == res2.fills_by_agent
    assert res1.violations_by_agent == res2.violations_by_agent
    assert res1.kill_switch_events == res2.kill_switch_events
    assert res1.traces_by_agent == res2.traces_by_agent


def test_strict_no_lookahead_and_future_perturbation_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MarketDataEvent leaks no fair value/future ts and future jumps do not alter past decisions."""
    assert "fair_value" not in MarketDataEvent.__dataclass_fields__
    assert "future_fair_value" not in MarketDataEvent.__dataclass_fields__

    cfg = load_config()
    seed = int(cfg["splits_and_evaluation"]["sample_run_seed"])
    t0_ms = 15_000
    tox_horizon = int(cfg["price_and_flow_regimes"]["toxic_heavy"]["informed_horizon_ms"])
    fv_step = int(cfg["simulation_horizon"]["fair_value_step_ms"])
    # Perturb strictly beyond t0 + informed_horizon_ms so even InformedTrader cannot see it before t0.
    perturb_after_ms = t0_ms + tox_horizon + fv_step

    class SpyWrapper(ToxicityAwareAgent):
        """Proxy recording every causal MarketDataEvent and emitted action before t0."""

        def __init__(self, agent_id: str, config: dict[str, Any]) -> None:
            super().__init__(agent_id, config)
            self.observed_md_ts: list[int] = []
            self.decisions_before_t0: list[tuple[str, int, tuple[OrderAction, ...]]] = []

        def reset(self, seed_val: int, config: dict[str, Any]) -> None:
            super().reset(seed_val, config)
            self.observed_md_ts.clear()
            self.decisions_before_t0.clear()

        def on_market_data(self, event: MarketDataEvent) -> list[OrderAction]:
            self.observed_md_ts.append(event.timestamp_ms)
            actions = super().on_market_data(event)
            if event.timestamp_ms <= t0_ms:
                self.decisions_before_t0.append(("MD", event.timestamp_ms, tuple(actions)))
            return actions

        def on_fill(self, event: FillEvent) -> list[OrderAction]:
            actions = super().on_fill(event)
            if event.timestamp_ms <= t0_ms:
                self.decisions_before_t0.append(("FILL", event.timestamp_ms, tuple(actions)))
            return actions

        def on_timer(self, event: TimerEvent) -> list[OrderAction]:
            actions = super().on_timer(event)
            if event.timestamp_ms <= t0_ms:
                self.decisions_before_t0.append(("TIMER", event.timestamp_ms, tuple(actions)))
            return actions

    spy_base = SpyWrapper("spy_tox", cfg)
    res_base = SimulationEngine(cfg).run_episode([spy_base], seed=seed, regime="toxic_heavy")

    # Verify timestamps received by agent are strictly monotonic non-decreasing and within horizon.
    assert spy_base.observed_md_ts
    assert all(
        spy_base.observed_md_ts[i] <= spy_base.observed_md_ts[i + 1]
        for i in range(len(spy_base.observed_md_ts) - 1)
    )

    orig_from_config = FairValueProcess.from_config

    def perturbed_from_config(
        config: dict[str, Any],
        regime: str,
        rng: np.random.Generator,
        max_informed_horizon_ms: int | None = None,
    ) -> FairValueProcess:
        proc = orig_from_config(config, regime, rng, max_informed_horizon_ms)
        cutoff_idx = (perturb_after_ms // proc.step_ms) + 1
        for idx in range(cutoff_idx, len(proc._grid)):
            proc._grid[idx] += 50.0
        return proc

    monkeypatch.setattr(FairValueProcess, "from_config", classmethod(lambda cls, *a, **kw: perturbed_from_config(*a, **kw)))

    spy_pert = SpyWrapper("spy_tox", cfg)
    res_pert = SimulationEngine(cfg).run_episode([spy_pert], seed=seed, regime="toxic_heavy")

    # Decisions, fills, traces, and mid_series up to t0_ms must be 100% identical.
    assert spy_base.decisions_before_t0 == spy_pert.decisions_before_t0
    assert [f for f in res_base.fills_by_agent["spy_tox"] if f.timestamp_ms <= t0_ms] == [
        f for f in res_pert.fills_by_agent["spy_tox"] if f.timestamp_ms <= t0_ms
    ]
    assert [t for t in res_base.traces_by_agent["spy_tox"] if t.timestamp_ms <= t0_ms] == [
        t for t in res_pert.traces_by_agent["spy_tox"] if t.timestamp_ms <= t0_ms
    ]
    assert [p for p in res_base.mid_series if p[0] <= t0_ms] == [
        p for p in res_pert.mid_series if p[0] <= t0_ms
    ]
    # Sanity check: the future perturbation actually changed the post-cutoff fair value!
    assert res_base.fair_series[-1][1] != res_pert.fair_series[-1][1]


def test_trade_events_conserve_taker_volume() -> None:
    """Verify per-taker-fill TRADE events conserve volume and preserve aggressor sides."""
    cfg = load_config()
    inner = ToxicityAwareAgent("tox_rec", cfg)
    recorded_trades: list[MarketDataEvent] = []
    recorded_fill_ids: list[str] = []

    class RecordingAgent(ToxicityAwareAgent):
        def on_market_data(self, event: MarketDataEvent) -> list[OrderAction]:
            if event.event_type == "TRADE":
                recorded_trades.append(event)
            return super().on_market_data(event)

        def on_fill(self, event: FillEvent) -> list[OrderAction]:
            recorded_fill_ids.append(event.fill.fill_id)
            return super().on_fill(event)

    _ = inner
    agent = RecordingAgent("tox_rec", cfg)
    res = SimulationEngine(cfg).run_episode([agent], seed=1000, regime="toxic_heavy")

    ledger = res.extra["book_fill_ledger"]
    taker_fills = [f for f in ledger if not f.is_maker]
    assert len(taker_fills) > 0
    assert len(recorded_trades) == len(taker_fills)
    assert sum(ev.last_trade_size or 0 for ev in recorded_trades) == sum(
        f.size for f in taker_fills
    )
    for ev, tf in zip(recorded_trades, taker_fills, strict=True):
        assert ev.last_trade_side == tf.side
        assert ev.last_trade_size == tf.size
        assert ev.last_trade_price_ticks == tf.price_ticks

    # Verify agent on_fill was called exactly once per fill for that agent.
    assert recorded_fill_ids == [f.fill_id for f in res.fills_by_agent["tox_rec"]]


def test_initial_mark_price_never_reads_fair_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove no observable/init code path reads latent fair_value_at (only _analysis_fair_value)."""
    cfg = load_config()
    cfg["simulation_horizon"]["episode_duration_ms"] = 5
    cfg["simulation_horizon"]["timer_interval_ms"] = 5
    cfg["price_and_flow_regimes"]["no_informed"]["noise_arrival_rate_hz"] = 0.0
    cfg["price_and_flow_regimes"]["no_informed"]["informed_arrival_rate_hz"] = 0.0

    orig_fv = FairValueProcess.fair_value_at

    def guarded_fv(self: FairValueProcess, t_ms: int) -> float:
        caller = inspect.stack()[1].function
        if caller != "_analysis_fair_value":
            raise AssertionError(f"Non-analysis caller accessed fair_value_at: {caller}")
        return orig_fv(self, t_ms)

    monkeypatch.setattr(FairValueProcess, "fair_value_at", guarded_fv)

    class NoOpAgent(MarketMaker):
        def on_market_data(self, event: MarketDataEvent) -> list[OrderAction]:
            return []

    res = SimulationEngine(cfg).run_episode([NoOpAgent("noop", cfg)], seed=42, regime="no_informed")
    assert res.total_events >= 1
    assert res.fills_by_agent["noop"] == []


def test_agent_decisions_invariant_to_future_fair_value_in_no_informed_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify agent decisions at <= t0_ms are invariant to fair-value perturbations from t0_ms+1."""
    cfg = load_config()
    seed = int(cfg["splits_and_evaluation"]["test_seeds"][0])
    fv_step = int(cfg["simulation_horizon"]["fair_value_step_ms"])
    # Align t0_ms on a grid boundary so fair_value_at(t <= t0_ms) never reads index >= cutoff_idx.
    t0_ms = (20_000 // fv_step) * fv_step

    class DecisionSpy(ToxicityAwareAgent):
        def __init__(self, agent_id: str, config: dict[str, Any]) -> None:
            super().__init__(agent_id, config)
            self.decisions_le_t0: list[tuple[str, int, tuple[OrderAction, ...]]] = []

        def reset(self, seed_val: int, config: dict[str, Any]) -> None:
            super().reset(seed_val, config)
            self.decisions_le_t0.clear()

        def on_market_data(self, event: MarketDataEvent) -> list[OrderAction]:
            actions = super().on_market_data(event)
            if event.timestamp_ms <= t0_ms:
                self.decisions_le_t0.append(("MD", event.timestamp_ms, tuple(actions)))
            return actions

        def on_fill(self, event: FillEvent) -> list[OrderAction]:
            actions = super().on_fill(event)
            if event.timestamp_ms <= t0_ms:
                self.decisions_le_t0.append(("FILL", event.timestamp_ms, tuple(actions)))
            return actions

        def on_timer(self, event: TimerEvent) -> list[OrderAction]:
            actions = super().on_timer(event)
            if event.timestamp_ms <= t0_ms:
                self.decisions_le_t0.append(("TIMER", event.timestamp_ms, tuple(actions)))
            return actions

    spy_base = DecisionSpy("spy_no_inf", cfg)
    res_base = SimulationEngine(cfg).run_episode([spy_base], seed=seed, regime="no_informed")

    orig_from_config = FairValueProcess.from_config

    def perturbed_from_config(
        config: dict[str, Any],
        regime: str,
        rng: np.random.Generator,
        max_informed_horizon_ms: int | None = None,
    ) -> FairValueProcess:
        proc = orig_from_config(config, regime, rng, max_informed_horizon_ms)
        # Perturb immediately from t0_ms + 1 onwards (next grid node beyond t0_ms).
        cutoff_idx = (t0_ms // proc.step_ms) + 1
        for idx in range(cutoff_idx, len(proc._grid)):
            proc._grid[idx] += 50.0
        return proc

    monkeypatch.setattr(
        FairValueProcess,
        "from_config",
        classmethod(lambda cls, *a, **kw: perturbed_from_config(*a, **kw)),
    )

    spy_pert = DecisionSpy("spy_no_inf", cfg)
    res_pert = SimulationEngine(cfg).run_episode([spy_pert], seed=seed, regime="no_informed")

    assert spy_base.decisions_le_t0
    assert spy_base.decisions_le_t0 == spy_pert.decisions_le_t0
    assert res_base.fair_series[-1][1] != res_pert.fair_series[-1][1]



