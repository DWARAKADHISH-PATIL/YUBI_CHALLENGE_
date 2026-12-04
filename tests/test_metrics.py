"""Unit tests for episode metrics, markouts, bootstrap CIs, and toxicity calibration."""

from __future__ import annotations

import pytest

from src.metrics.analytics import (
    EpisodeMetrics,
    aggregate_strategy_metrics,
    bootstrap_ci,
    compute_episode_metrics,
    compute_toxicity_calibration,
)
from src.sim.config import load_config
from src.sim.models import AgentTracePoint, Fill, RiskViolation, SimulationResult


def _make_sample_result() -> SimulationResult:
    """Build a deterministic synthetic SimulationResult for exact metric checks."""
    mid_series = [
        (0, 100.00),
        (100, 100.00),
        (200, 100.05),
        (1100, 100.10),
        (1500, 100.10),
        (1600, 100.02),
        (2450, 99.95),
        (2500, 99.95),
    ]
    fills = [
        Fill("f1", "o1", "mm", "n1", "BUY", 9998, 99.98, 4, 100, True, fee=0.04),
        Fill("f2", "o2", "mm", "n2", "SELL", 10012, 100.12, 2, 1500, True, fee=0.02),
        # Tail fill at 2450: excluded from 100ms (2550 > 2500) and 1000ms (3450 > 2500).
        Fill("f3", "o3", "mm", "n3", "BUY", 9990, 99.90, 10, 2450, True, fee=0.10),
    ]
    # Cumulative cash & inventory per trace:
    # t=0: inv=0, cash=0, mid=100.00 -> mtm=0.00
    # t=100: inv=4, cash=-(399.92+0.04)=-399.96, mid=100.00 -> mtm=0.04
    # t=1500: inv=2, cash=-399.96+(200.24-0.02)=-199.74, mid=100.10 -> mtm=0.46
    # t=2500: inv=12, cash=-199.74-(999.00+0.10)=-1198.84, mid=99.95 -> mtm=0.56
    traces = [
        AgentTracePoint(1, 0, 100.00, 100.00, 0, 0.0, 0.0, 9998, 10002, toxicity_signal=0.1),
        AgentTracePoint(2, 100, 100.00, 100.00, 4, -399.96, 0.04, 9998, 10002, toxicity_signal=0.2),
        AgentTracePoint(3, 1500, 100.10, 100.10, 2, -199.74, 0.46, None, None, toxicity_signal=0.4),
        AgentTracePoint(4, 2500, 99.95, 99.95, 12, -1198.84, 0.56, 9990, 10000, toxicity_signal=0.8),
    ]
    return SimulationResult(
        seed=7,
        regime="calm",
        sensitivity=None,
        config_hash="abc123",
        agent_ids=["mm"],
        fills_by_agent={"mm": fills},
        traces_by_agent={"mm": traces},
        violations_by_agent={
            "mm": [RiskViolation(100, "mm", "MAX_ORDER_SIZE", "CLIPPED", "clipped")]
        },
        kill_switch_events=[],
        mid_series=mid_series,
        fair_series=[(0, 100.0), (2500, 99.95)],
        decision_latencies_us={"mm": [10.0, 20.0, 30.0, 40.0]},
    )


def test_compute_episode_metrics_markouts_and_truncation() -> None:
    """Verify exact PnL, markout signs, horizon truncation exclusion, and reconciliation."""
    cfg = load_config()
    horizons = [int(h) for h in cfg["simulation_horizon"]["markout_horizons_ms"]]
    result = _make_sample_result()

    ep = compute_episode_metrics(result, "mm", "fixed_spread", horizons)

    expected_pnl = -1198.84 + 12 * 99.95
    assert ep.total_pnl == pytest.approx(expected_pnl)
    assert ep.total_volume == 16
    assert ep.fill_count == 3
    assert ep.pnl_per_unit_volume == pytest.approx(expected_pnl / 16.0)
    assert ep.risk_violations == 1
    assert ep.kill_switch_triggered is False
    # 3 active quote traces (t=0, 100, 2500), 3 fills -> 1.0
    assert ep.fill_rate == pytest.approx(1.0)

    # Spread capture across all 3 fills:
    # f1: 4*(100.00-99.98)=0.08; f2: 2*(-(100.10-100.12))=0.04; f3: 10*(99.95-99.90)=0.50
    expected_sc = (0.08 + 0.04 + 0.50) / 16.0
    assert ep.spread_capture == pytest.approx(expected_sc)

    # Markout 100ms: f1 (4*(100.05-99.98)=0.28) + f2 (2*(-(100.02-100.12))=0.20), f3 truncated!
    assert ep.markouts[100] == pytest.approx((0.28 + 0.20) / 6.0)
    # Markout 1000ms: f1 (4*(100.10-99.98)=0.48) + f2 (2*(-(99.95-100.12))=0.34), f3 truncated!
    assert ep.markouts[1000] == pytest.approx((0.48 + 0.34) / 6.0)
    # Markout 10000ms: all fills truncated -> 0.0.
    assert ep.markouts[10000] == pytest.approx(0.0)

    # Adverse selection at 1000ms (favorable moves -> negative adverse cost):
    # f1: -1*(100.10-100.00)=-0.10; f2: +1*(99.95-100.10)=-0.15
    expected_adv = (4 * (-0.10) + 2 * (-0.15)) / 6.0
    assert ep.adverse_selection_cost == pytest.approx(expected_adv)

    # Verify reconciliation check fails on corrupted trace inventory.
    bad_result = _make_sample_result()
    bad_result.traces_by_agent["mm"][-1].inventory = 999
    with pytest.raises(ValueError):
        compute_episode_metrics(bad_result, "mm", "fixed_spread", horizons, verify_reconciliation=True)


def test_adverse_markout_sign_when_price_moves_against_maker() -> None:
    """Verify negative markout and positive adverse_selection_cost when price moves against fill."""
    mid_series = [(0, 100.00), (100, 100.00), (1100, 99.80)]
    fills = [Fill("f1", "o1", "mm", "n1", "BUY", 10000, 100.00, 5, 100, True)]
    traces = [
        AgentTracePoint(1, 0, 100.00, 100.00, 0, 0.0, 0.0, 10000, 10002),
        AgentTracePoint(2, 1100, 99.80, 99.80, 5, -500.0, -1.0, 9980, 9982),
    ]
    res = SimulationResult(
        seed=1,
        regime="toxic_heavy",
        sensitivity=None,
        config_hash="h",
        agent_ids=["mm"],
        fills_by_agent={"mm": fills},
        traces_by_agent={"mm": traces},
        violations_by_agent={"mm": []},
        kill_switch_events=[],
        mid_series=mid_series,
        fair_series=[],
    )
    ep = compute_episode_metrics(res, "mm", "naive_mid", [1000])
    assert ep.markouts[1000] == pytest.approx(-0.20)
    assert ep.adverse_selection_cost == pytest.approx(0.20)
    assert ep.max_drawdown == pytest.approx(1.0)


def test_bootstrap_ci_determinism_and_edge_cases() -> None:
    """Verify bootstrap_ci is deterministic, handles n=0/n=1, and rejects invalid inputs."""
    vals = [1.0, 3.0, 5.0, 7.0, 9.0]
    ci1 = bootstrap_ci(vals, n_resamples=500, confidence=0.95, seed=42)
    ci2 = bootstrap_ci(vals, n_resamples=500, confidence=0.95, seed=42)
    assert ci1 == ci2
    assert ci1["mean"] == pytest.approx(5.0)
    assert ci1["ci_low"] <= ci1["mean"] <= ci1["ci_high"]
    assert ci1["n"] == 5

    assert bootstrap_ci([]) == {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0, "n": 0}
    assert bootstrap_ci([4.2]) == {"mean": 4.2, "ci_low": 4.2, "ci_high": 4.2, "std": 0.0, "n": 1}

    with pytest.raises(ValueError):
        bootstrap_ci(vals, n_resamples=0)
    with pytest.raises(ValueError):
        bootstrap_ci(vals, confidence=1.0)


def test_aggregate_strategy_metrics() -> None:
    """Verify aggregate_strategy_metrics summarizes multiple episodes and handles empty lists."""
    assert aggregate_strategy_metrics([])["n_episodes"] == 0

    ep1 = EpisodeMetrics(
        seed=1, regime="calm", agent_id="mm", strategy="fixed_spread",
        total_pnl=10.0, total_volume=100, fill_count=10, pnl_per_unit_volume=0.1,
        sharpe_ratio=1.5, max_drawdown=2.0, fill_rate=0.5, spread_capture=0.02,
        adverse_selection_cost=0.01, markouts={100: 0.01, 1000: 0.02},
        inventory_mean=1.0, inventory_std=2.0, inventory_min=-5, inventory_max=5,
        inventory_p95_abs=4.0, latency_p50_us=10.0, latency_p95_us=20.0, latency_p99_us=25.0,
        risk_violations=1, kill_switch_triggered=False,
    )
    ep2 = EpisodeMetrics(
        seed=2, regime="calm", agent_id="mm", strategy="fixed_spread",
        total_pnl=20.0, total_volume=200, fill_count=20, pnl_per_unit_volume=0.1,
        sharpe_ratio=2.5, max_drawdown=4.0, fill_rate=0.7, spread_capture=0.03,
        adverse_selection_cost=0.01, markouts={100: 0.02, 1000: 0.04},
        inventory_mean=-1.0, inventory_std=3.0, inventory_min=-8, inventory_max=6,
        inventory_p95_abs=6.0, latency_p50_us=12.0, latency_p95_us=24.0, latency_p99_us=30.0,
        risk_violations=2, kill_switch_triggered=True,
    )

    agg = aggregate_strategy_metrics([ep1, ep2], n_resamples=200, seed=42)
    assert agg["n_episodes"] == 2
    assert agg["seeds"] == [1, 2]
    assert agg["total_pnl"]["mean"] == pytest.approx(15.0)
    assert agg["total_risk_violations"] == 3
    assert agg["kill_switch_count"] == 1
    assert agg["kill_switch_rate"] == pytest.approx(0.5)
    assert agg["markouts"][100]["mean"] == pytest.approx(0.015)
    assert agg["markouts"][1000]["mean"] == pytest.approx(0.03)


def test_compute_toxicity_calibration() -> None:
    """Verify toxicity calibration computes binned reliability, ECE, Brier, and correlation."""
    empty_cal = compute_toxicity_calibration([], "mm", horizon_ms=1000, n_bins=5)
    assert empty_cal["n_samples"] == 0
    assert empty_cal["count"] == [0] * 5

    mid_series = [
        (0, 100.00),
        (500, 100.01),
        (1000, 100.01),
        (1500, 100.02),
        (2000, 100.25),
        (2500, 100.50),
        (3000, 100.50),
    ]
    traces = [
        AgentTracePoint(1, 0, 100.00, 100.00, 0, 0.0, 0.0, 9999, 10001, toxicity_signal=0.05),
        AgentTracePoint(2, 500, 100.01, 100.01, 0, 0.0, 0.0, 9999, 10001, toxicity_signal=0.10),
        AgentTracePoint(3, 1000, 100.01, 100.01, 0, 0.0, 0.0, 9999, 10001, toxicity_signal=0.80),
        AgentTracePoint(4, 1500, 100.02, 100.02, 0, 0.0, 0.0, 9999, 10001, toxicity_signal=0.90),
        # Truncated at horizon=1000 (2500 + 1000 > 3000).
        AgentTracePoint(5, 2500, 100.50, 100.50, 0, 0.0, 0.0, 9999, 10001, toxicity_signal=0.99),
    ]
    res = SimulationResult(
        seed=1, regime="toxic_heavy", sensitivity=None, config_hash="h",
        agent_ids=["mm"], fills_by_agent={"mm": []}, traces_by_agent={"mm": traces},
        violations_by_agent={"mm": []}, kill_switch_events=[],
        mid_series=mid_series, fair_series=[],
    )
    cal = compute_toxicity_calibration([res], "mm", horizon_ms=1000, n_bins=5, move_threshold=0.10)
    assert cal["n_samples"] == 4
    assert sum(cal["count"]) == 4
    assert 0.0 <= cal["brier_score"] <= 1.0
    assert 0.0 <= cal["ece"] <= 1.0
    assert cal["pearson_r"] > 0.5
