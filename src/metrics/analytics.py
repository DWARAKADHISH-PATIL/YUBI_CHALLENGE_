"""Quantitative episode metrics, markouts, bootstrap CIs, and toxicity calibration."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.sim.models import AgentTracePoint, Fill, SimulationResult


@dataclass(slots=True)
class EpisodeMetrics:
    """JSON-serializable summary metrics for one agent in a single simulation episode.

    Conventions:
    - `total_pnl`: Net mark-to-market PnL in USD (`cash + inventory * final_mid`, net of fees).
    - `sharpe_ratio`: Per-episode step Sharpe `sqrt(N) * mean(d_pnl) / std(d_pnl, ddof=1)`
      computed from MTM PnL increments across traces (`0.0` when `< 2` increments or zero std).
    - `max_drawdown`: Non-negative magnitude of peak-to-trough drop in MTM PnL.
    - `fill_rate`: `min(1.0, fill_count / active_quote_traces)` bounded in `[0.0, 1.0]`.
    - `spread_capture`: Volume-weighted mean signed half-spread at fill time in USD/share:
      `sign * (mid(t_fill) - fill_price)` where `sign = +1` (BUY) / `-1` (SELL).
    - `markouts`: Volume-weighted mean markout in USD/share at each horizon `h` (ms):
      `sign * (mid(t_fill + h) - fill_price)`, skipping tail fills where `t_fill + h > last_t`
      to avoid horizon truncation bias.
    - `adverse_selection_cost`: Volume-weighted mean post-fill mid move against the maker
      at the reference horizon (`1000` ms if present, else longest horizon):
      `-sign * (mid(t_fill + ref_h) - mid(t_fill))`, positive when adverse.
    """

    seed: int
    regime: str
    agent_id: str
    strategy: str
    total_pnl: float
    total_volume: int
    fill_count: int
    pnl_per_unit_volume: float
    sharpe_ratio: float
    max_drawdown: float
    fill_rate: float
    spread_capture: float
    adverse_selection_cost: float
    markouts: dict[int, float]
    inventory_mean: float
    inventory_std: float
    inventory_min: int
    inventory_max: int
    inventory_p95_abs: float
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    risk_violations: int
    kill_switch_triggered: bool


def _extract_mid_arrays(
    mid_series: Sequence[tuple[int, float]],
) -> tuple[list[int], list[float]]:
    """Extract parallel sorted timestamp and mid-price lists from mid_series."""
    if not mid_series:
        return [], []
    # Preserve chronological order; sort stably only if out-of-order timestamps exist.
    is_sorted = all(
        mid_series[i][0] <= mid_series[i + 1][0] for i in range(len(mid_series) - 1)
    )
    ordered = mid_series if is_sorted else sorted(mid_series, key=lambda pair: pair[0])
    return [int(t) for t, _ in ordered], [float(m) for _, m in ordered]


def _lookup_mid_at(mid_times: list[int], mid_prices: list[float], timestamp_ms: int) -> float:
    """Look up the latest mid price at or before `timestamp_ms` via bisect."""
    idx = bisect_right(mid_times, timestamp_ms) - 1
    if idx < 0:
        return mid_prices[0]
    return mid_prices[idx]


def _reconcile_fills_and_traces(
    fills: Sequence[Fill],
    traces: Sequence[AgentTracePoint],
    final_mid: float,
    tol: float = 1e-3,
    verify: bool = True,
) -> float:
    """Compute net MTM PnL from fills and verify reconciliation with the final trace."""
    gross_cash = 0.0
    total_fees = 0.0
    inv_from_fills = 0
    for fill in fills:
        notional = fill.price * fill.size
        if fill.side == "BUY":
            inv_from_fills += fill.size
            gross_cash -= notional
        else:
            inv_from_fills -= fill.size
            gross_cash += notional
        total_fees += fill.fee

    net_cash = gross_cash - total_fees
    reconciled_pnl = net_cash + inv_from_fills * final_mid

    if verify and traces:
        last_trace = traces[-1]
        if last_trace.inventory != inv_from_fills:
            raise ValueError(
                f"Inventory reconciliation failed: trace={last_trace.inventory}, "
                f"fills={inv_from_fills}"
            )
        trace_mid = last_trace.mid_price if last_trace.mid_price is not None else final_mid
        expected_trace_pnl = net_cash + inv_from_fills * trace_mid
        if not math.isclose(last_trace.mtm_pnl, expected_trace_pnl, rel_tol=0.0, abs_tol=tol):
            raise ValueError(
                f"PnL reconciliation failed: trace mtm_pnl={last_trace.mtm_pnl:.6f}, "
                f"expected cash+inv*mid-fees={expected_trace_pnl:.6f}"
            )
        cash_matches_net = math.isclose(last_trace.cash, net_cash, rel_tol=0.0, abs_tol=tol)
        cash_matches_gross = math.isclose(last_trace.cash, gross_cash, rel_tol=0.0, abs_tol=tol)
        if not (cash_matches_net or cash_matches_gross):
            raise ValueError(
                f"Cash reconciliation failed: trace cash={last_trace.cash:.6f}, "
                f"expected net={net_cash:.6f} or gross={gross_cash:.6f}"
            )

    return float(reconciled_pnl)


def _compute_sharpe_and_drawdown(traces: Sequence[AgentTracePoint]) -> tuple[float, float]:
    """Compute per-episode step Sharpe and peak-to-trough max drawdown from MTM PnL traces."""
    if not traces:
        return 0.0, 0.0

    pnls = [float(t.mtm_pnl) for t in traces]

    peak = 0.0
    max_dd = 0.0
    for pnl in pnls:
        if pnl > peak:
            peak = pnl
        dd = peak - pnl
        if dd > max_dd:
            max_dd = dd

    if len(pnls) < 3:
        # With fewer than 2 increments (e.g. 0 or 1), sample std is undefined.
        if len(pnls) < 2:
            return 0.0, float(max_dd)
        # Exactly 2 points -> 1 increment -> zero degrees of freedom for ddof=1.
        return 0.0, float(max_dd)

    increments = np.diff(np.asarray(pnls, dtype=float))
    std = float(np.std(increments, ddof=1))
    if std <= 1e-12:
        return 0.0, float(max_dd)

    mean_inc = float(np.mean(increments))
    sharpe = float(math.sqrt(len(increments)) * (mean_inc / std))
    return sharpe, float(max_dd)


def _compute_fill_microstructure(
    fills: Sequence[Fill],
    mid_times: list[int],
    mid_prices: list[float],
    markout_horizons_ms: Sequence[int],
) -> tuple[float, float, dict[int, float]]:
    """Compute volume-weighted spread capture, adverse selection cost, and markouts.

    Fills whose post-fill horizon `t_fill + h` exceeds `mid_times[-1]` are excluded
    for horizon `h` to avoid horizon truncation bias near the end of an episode.
    """
    horizons = [int(h) for h in markout_horizons_ms]
    markouts: dict[int, float] = {h: 0.0 for h in horizons}
    if not fills or not mid_times:
        return 0.0, 0.0, markouts

    last_t = mid_times[-1]
    total_vol = 0
    weighted_spread = 0.0

    fill_mids: list[float] = []
    for fill in fills:
        sign = 1.0 if fill.side == "BUY" else -1.0
        mid_at_fill = _lookup_mid_at(mid_times, mid_prices, fill.timestamp_ms)
        fill_mids.append(mid_at_fill)
        weighted_spread += fill.size * sign * (mid_at_fill - fill.price)
        total_vol += fill.size

    spread_capture = weighted_spread / total_vol if total_vol > 0 else 0.0

    for h in horizons:
        elig_vol = 0
        weighted_mo = 0.0
        for fill in fills:
            target_t = fill.timestamp_ms + h
            if target_t > last_t:
                continue
            sign = 1.0 if fill.side == "BUY" else -1.0
            mid_future = _lookup_mid_at(mid_times, mid_prices, target_t)
            weighted_mo += fill.size * sign * (mid_future - fill.price)
            elig_vol += fill.size
        markouts[h] = weighted_mo / elig_vol if elig_vol > 0 else 0.0

    if 1000 in horizons:
        ref_h = 1000
    elif horizons:
        ref_h = max(horizons)
    else:
        ref_h = 1000

    elig_adv_vol = 0
    weighted_adv = 0.0
    for fill, mid_at_fill in zip(fills, fill_mids, strict=True):
        target_t = fill.timestamp_ms + ref_h
        if target_t > last_t:
            continue
        sign = 1.0 if fill.side == "BUY" else -1.0
        mid_future = _lookup_mid_at(mid_times, mid_prices, target_t)
        weighted_adv += fill.size * (-sign * (mid_future - mid_at_fill))
        elig_adv_vol += fill.size

    adverse_selection_cost = weighted_adv / elig_adv_vol if elig_adv_vol > 0 else 0.0
    return float(spread_capture), float(adverse_selection_cost), markouts


def _compute_inventory_stats(
    traces: Sequence[AgentTracePoint],
) -> tuple[float, float, int, int, float]:
    """Compute inventory mean, std, min, max, and 95th percentile of |inventory|."""
    if not traces:
        return 0.0, 0.0, 0, 0, 0.0
    invs = np.asarray([t.inventory for t in traces], dtype=float)
    return (
        float(np.mean(invs)),
        float(np.std(invs, ddof=0)),
        int(np.min(invs)),
        int(np.max(invs)),
        float(np.percentile(np.abs(invs), 95)),
    )


def _compute_latency_stats(latencies_us: Sequence[float]) -> tuple[float, float, float]:
    """Compute p50, p95, and p99 decision latency percentiles in microseconds."""
    if not latencies_us:
        return 0.0, 0.0, 0.0
    arr = np.asarray(latencies_us, dtype=float)
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return float(p50), float(p95), float(p99)


def compute_episode_metrics(
    result: SimulationResult,
    agent_id: str,
    strategy: str,
    markout_horizons_ms: list[int],
    verify_reconciliation: bool = True,
) -> EpisodeMetrics:
    """Compute full EpisodeMetrics for `agent_id` from a completed SimulationResult."""
    fills = result.fills_by_agent.get(agent_id, [])
    traces = result.traces_by_agent.get(agent_id, [])
    violations = result.violations_by_agent.get(agent_id, [])
    latencies = result.decision_latencies_us.get(agent_id, [])

    mid_times, mid_prices = _extract_mid_arrays(result.mid_series)
    if mid_prices:
        final_mid = mid_prices[-1]
    else:
        trace_mids = [t.mid_price for t in traces if t.mid_price is not None]
        final_mid = float(trace_mids[-1]) if trace_mids else 0.0

    total_pnl = _reconcile_fills_and_traces(
        fills=fills,
        traces=traces,
        final_mid=final_mid,
        verify=verify_reconciliation,
    )

    fill_count = len(fills)
    total_volume = int(sum(f.size for f in fills))
    pnl_per_unit_volume = float(total_pnl / total_volume) if total_volume > 0 else 0.0

    sharpe_ratio, max_drawdown = _compute_sharpe_and_drawdown(traces)

    active_quote_traces = sum(
        1 for t in traces if t.bid_ticks is not None or t.ask_ticks is not None
    )
    if active_quote_traces > 0:
        fill_rate = min(1.0, max(0.0, fill_count / active_quote_traces))
    else:
        fill_rate = 1.0 if fill_count > 0 else 0.0

    spread_capture, adverse_selection_cost, markouts = _compute_fill_microstructure(
        fills=fills,
        mid_times=mid_times,
        mid_prices=mid_prices,
        markout_horizons_ms=markout_horizons_ms,
    )

    inv_mean, inv_std, inv_min, inv_max, inv_p95_abs = _compute_inventory_stats(traces)
    lat_p50, lat_p95, lat_p99 = _compute_latency_stats(latencies)

    kill_switch_triggered = any(v.action_taken == "KILL_SWITCH" for v in violations) or any(
        ev.get("agent_id") == agent_id for ev in result.kill_switch_events
    )

    return EpisodeMetrics(
        seed=int(result.seed),
        regime=str(result.regime),
        agent_id=str(agent_id),
        strategy=str(strategy),
        total_pnl=float(total_pnl),
        total_volume=total_volume,
        fill_count=fill_count,
        pnl_per_unit_volume=float(pnl_per_unit_volume),
        sharpe_ratio=float(sharpe_ratio),
        max_drawdown=float(max_drawdown),
        fill_rate=float(fill_rate),
        spread_capture=float(spread_capture),
        adverse_selection_cost=float(adverse_selection_cost),
        markouts=markouts,
        inventory_mean=inv_mean,
        inventory_std=inv_std,
        inventory_min=inv_min,
        inventory_max=inv_max,
        inventory_p95_abs=inv_p95_abs,
        latency_p50_us=lat_p50,
        latency_p95_us=lat_p95,
        latency_p99_us=lat_p99,
        risk_violations=len(violations),
        kill_switch_triggered=bool(kill_switch_triggered),
    )


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute a deterministic percentile bootstrap confidence interval for the mean."""
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0, "n": 0}

    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0, "n": 1}

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[indices].mean(axis=1)

    alpha = 1.0 - confidence
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    std = float(np.std(arr, ddof=1))

    return {
        "mean": mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std": std,
        "n": n,
    }


def aggregate_strategy_metrics(
    episodes: list[EpisodeMetrics],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate EpisodeMetrics across seeds with bootstrap CIs for key metrics."""
    if not episodes:
        return {
            "n_episodes": 0,
            "seeds": [],
            "markouts": {},
        }

    scalar_fields = (
        "total_pnl",
        "sharpe_ratio",
        "max_drawdown",
        "fill_rate",
        "spread_capture",
        "adverse_selection_cost",
        "pnl_per_unit_volume",
        "latency_p95_us",
    )

    aggregated: dict[str, Any] = {
        "strategy": episodes[0].strategy,
        "regime": episodes[0].regime,
        "n_episodes": len(episodes),
        "seeds": [int(ep.seed) for ep in episodes],
        "total_volume": bootstrap_ci(
            [float(ep.total_volume) for ep in episodes],
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        ),
        "fill_count": bootstrap_ci(
            [float(ep.fill_count) for ep in episodes],
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        ),
        "total_risk_violations": int(sum(ep.risk_violations for ep in episodes)),
        "kill_switch_count": int(sum(1 for ep in episodes if ep.kill_switch_triggered)),
        "kill_switch_rate": float(
            sum(1 for ep in episodes if ep.kill_switch_triggered) / len(episodes)
        ),
    }

    for field_name in scalar_fields:
        vals = [float(getattr(ep, field_name)) for ep in episodes]
        aggregated[field_name] = bootstrap_ci(
            vals, n_resamples=n_resamples, confidence=confidence, seed=seed
        )

    all_horizons = sorted({h for ep in episodes for h in ep.markouts})
    aggregated["markouts"] = {
        h: bootstrap_ci(
            [float(ep.markouts.get(h, 0.0)) for ep in episodes],
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
        for h in all_horizons
    }

    return aggregated


def compute_toxicity_calibration(
    results: list[SimulationResult],
    agent_id: str,
    horizon_ms: int = 1000,
    n_bins: int = 10,
    move_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate how well `trace.toxicity_signal` predicts large future mid moves.

    Constructs binary adverse-move labels `|mid(t + horizon_ms) - mid(t)| >= threshold`
    on strictly non-truncated trace timestamps (`t + horizon_ms <= last_t`) and returns
    a binned reliability curve alongside Brier score, ECE, and Pearson correlation.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")

    preds_list: list[float] = []
    abs_moves_list: list[float] = []

    for result in results:
        traces = result.traces_by_agent.get(agent_id, [])
        mid_times, mid_prices = _extract_mid_arrays(result.mid_series)
        if not traces or not mid_times:
            continue

        last_t = mid_times[-1]
        for trace in traces:
            if trace.toxicity_signal is None:
                continue
            target_t = trace.timestamp_ms + horizon_ms
            if target_t > last_t:
                continue
            mid_now = (
                float(trace.mid_price)
                if trace.mid_price is not None
                else _lookup_mid_at(mid_times, mid_prices, trace.timestamp_ms)
            )
            mid_fut = _lookup_mid_at(mid_times, mid_prices, target_t)
            preds_list.append(float(trace.toxicity_signal))
            abs_moves_list.append(abs(mid_fut - mid_now))

    if not preds_list:
        empty_edges = [float(x) for x in np.linspace(0.0, 1.0, n_bins + 1)]
        return {
            "bin_edges": empty_edges,
            "mean_pred": [0.0] * n_bins,
            "empirical_rate": [0.0] * n_bins,
            "count": [0] * n_bins,
            "horizon_ms": int(horizon_ms),
            # Diagnostic 75th-percentile move cutoff for reliability binning (not strategy threshold).
            "diagnostic_bin_threshold": float(move_threshold) if move_threshold is not None else 0.0,
            "n_samples": 0,
            "brier_score": 0.0,
            "ece": 0.0,
            "pearson_r": 0.0,
        }

    preds = np.asarray(preds_list, dtype=float)
    abs_moves = np.asarray(abs_moves_list, dtype=float)

    if move_threshold is None:
        threshold = max(float(np.percentile(abs_moves, 75)), 1e-9)
    else:
        threshold = float(move_threshold)

    labels = (abs_moves >= threshold).astype(float)

    low = min(0.0, float(np.min(preds)))
    high = max(1.0, float(np.max(preds)))
    if math.isclose(low, high):
        high = low + 1.0
    edges = np.linspace(low, high, n_bins + 1)

    bin_indices = np.clip(np.searchsorted(edges[1:-1], preds, side="right"), 0, n_bins - 1)

    mean_pred: list[float] = []
    empirical_rate: list[float] = []
    counts: list[int] = []
    ece = 0.0
    n_samples = len(preds)

    for b in range(n_bins):
        mask = bin_indices == b
        cnt = int(np.sum(mask))
        counts.append(cnt)
        if cnt > 0:
            mp = float(np.mean(preds[mask]))
            er = float(np.mean(labels[mask]))
            mean_pred.append(mp)
            empirical_rate.append(er)
            ece += (cnt / n_samples) * abs(er - mp)
        else:
            mean_pred.append(0.0)
            empirical_rate.append(0.0)

    brier_score = float(np.mean((preds - labels) ** 2))

    pred_std = float(np.std(preds))
    move_std = float(np.std(abs_moves))
    if pred_std > 1e-12 and move_std > 1e-12:
        pearson_r = float(np.corrcoef(preds, abs_moves)[0, 1])
    else:
        pearson_r = 0.0

    return {
        "bin_edges": [float(e) for e in edges],
        "mean_pred": mean_pred,
        "empirical_rate": empirical_rate,
        "count": counts,
        "horizon_ms": int(horizon_ms),
        # Diagnostic 75th-percentile move cutoff for reliability binning (not strategy threshold).
        "diagnostic_bin_threshold": float(threshold),
        "n_samples": n_samples,
        "brier_score": brier_score,
        "ece": float(ece),
        "pearson_r": pearson_r,
    }
