"""Benchmarking, leakage-free threshold calibration, sensitivity, and artifact export."""

from __future__ import annotations

import copy
import csv
import json
import logging
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

import src.sim.engine as _sim_engine
from src.agents.registry import create_agent, list_strategies
from src.metrics.analytics import (
    EpisodeMetrics,
    aggregate_strategy_metrics,
    compute_toxicity_calibration,
)
from src.sim.config import DEFAULT_ASSUMPTIONS_PATH, config_hash, load_config, load_raw_assumptions
from src.sim.models import AgentTracePoint, ReplayFrame, SimulationResult
from src.tournament.runner import compute_safe_episode_metrics, run_tournament, write_json

_DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (0.25, 0.32, 0.38, 0.42, 0.48, 0.55, 0.65)
_MAX_REPLAY_FRAMES: int = 600
_MAX_TRACE_POINTS: int = 350


def _worker_init() -> None:
    """Silence noisy per-order RiskManager warnings inside worker processes."""
    logging.getLogger().setLevel(logging.ERROR)


def _run_episode_worker(
    task: tuple[
        str,
        int,
        str,
        str | None,
        dict[str, Any],
        dict[str, Any] | None,
        list[int],
        bool,
        bool,
        bool,
    ],
) -> dict[str, Any]:
    """Execute one deterministic single-agent episode and return serialized outputs."""
    (
        strategy,
        seed,
        regime,
        sensitivity,
        config,
        overrides,
        markout_horizons_ms,
        keep_result_for_cal,
        keep_trace,
        keep_replay,
    ) = task

    agent_id = strategy
    agent = create_agent(strategy, agent_id=agent_id, config=config, overrides=overrides)
    engine = _sim_engine.SimulationEngine(config)
    result = engine.run_episode(
        [agent],
        seed=seed,
        regime=regime,
        sensitivity=sensitivity,
        record_replay=keep_replay,
    )
    metrics = compute_safe_episode_metrics(
        result=result,
        agent_id=agent_id,
        strategy=strategy,
        markout_horizons_ms=markout_horizons_ms,
    )

    out: dict[str, Any] = {
        "strategy": strategy,
        "seed": int(seed),
        "regime": regime,
        "sensitivity": sensitivity,
        "metrics": metrics,
    }
    if keep_result_for_cal:
        # Keep only mid_series and minimal trace fields needed by compute_toxicity_calibration.
        out["cal_result"] = SimulationResult(
            seed=result.seed,
            regime=result.regime,
            sensitivity=result.sensitivity,
            config_hash=result.config_hash,
            agent_ids=result.agent_ids,
            fills_by_agent={},
            traces_by_agent={
                agent_id: [
                    AgentTracePoint(
                        seq=t.seq,
                        timestamp_ms=t.timestamp_ms,
                        mid_price=t.mid_price,
                        fair_value=t.fair_value,
                        inventory=t.inventory,
                        cash=t.cash,
                        mtm_pnl=t.mtm_pnl,
                        bid_ticks=t.bid_ticks,
                        ask_ticks=t.ask_ticks,
                        toxicity_signal=t.toxicity_signal,
                        event_kind=t.event_kind,
                    )
                    for t in result.traces_by_agent.get(agent_id, [])
                ]
            },
            violations_by_agent={},
            kill_switch_events=[],
            mid_series=result.mid_series,
            fair_series=[],
        )
    if keep_trace:
        out["trace_payload"] = _build_trace_payload(result, agent_id, strategy, metrics)
    if keep_replay:
        out["replay_payload"] = _build_replay_payload(result, agent_id, strategy, metrics)
    return out


def _execute_tasks(
    tasks: list[tuple[Any, ...]],
    max_workers: int,
) -> list[dict[str, Any]]:
    """Run episode tasks in parallel across processes when beneficial, with safe fallback."""
    if max_workers <= 1 or len(tasks) <= 45:
        return [_run_episode_worker(task) for task in tasks]

    try:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_worker_init) as pool:
            return list(pool.map(_run_episode_worker, tasks, chunksize=4))
    except (OSError, PermissionError):
        return [_run_episode_worker(task) for task in tasks]


def _downsample_traces(traces: list[AgentTracePoint], max_points: int) -> list[AgentTracePoint]:
    """Keep FILL events and evenly spaced TIMER events up to `max_points`."""
    if len(traces) <= max_points:
        return traces

    fill_indices = [i for i, pt in enumerate(traces) if pt.event_kind == "FILL"]
    if len(fill_indices) >= max_points:
        chosen = np.unique(np.linspace(0, len(traces) - 1, max_points, dtype=int))
        return [traces[int(i)] for i in chosen]

    remaining = max_points - len(fill_indices)
    other_indices = [i for i, pt in enumerate(traces) if pt.event_kind != "FILL"]
    if len(other_indices) <= remaining:
        selected = sorted(set(fill_indices) | set(other_indices))
        return [traces[i] for i in selected]

    picks = np.unique(np.linspace(0, len(other_indices) - 1, remaining, dtype=int))
    sampled_others = {other_indices[int(p)] for p in picks}
    selected = sorted(set(fill_indices) | sampled_others)
    return [traces[i] for i in selected]


def _downsample_replay_frames(
    frames: list[ReplayFrame],
    max_frames: int,
) -> list[ReplayFrame]:
    """Evenly sample replay frames to `max_frames` while keeping start and end frames."""
    if len(frames) <= max_frames:
        return frames
    indices = np.unique(np.linspace(0, len(frames) - 1, max_frames, dtype=int))
    return [frames[int(i)] for i in indices]


def _build_trace_payload(
    result: SimulationResult,
    agent_id: str,
    strategy: str,
    metrics: EpisodeMetrics,
) -> dict[str, Any]:
    """Convert raw SimulationResult traces, fills, and violations into compact JSON."""
    raw_traces = result.traces_by_agent.get(agent_id, [])
    sampled = _downsample_traces(raw_traces, _MAX_TRACE_POINTS)
    points = [
        {
            "seq": int(pt.seq),
            "timestamp_ms": int(pt.timestamp_ms),
            "mid_price": float(pt.mid_price) if pt.mid_price is not None else None,
            "fair_value": float(pt.fair_value),
            "inventory": int(pt.inventory),
            "cash": float(pt.cash),
            "mtm_pnl": float(pt.mtm_pnl),
            "bid_ticks": int(pt.bid_ticks) if pt.bid_ticks is not None else None,
            "ask_ticks": int(pt.ask_ticks) if pt.ask_ticks is not None else None,
            "toxicity_signal": (
                float(pt.toxicity_signal) if pt.toxicity_signal is not None else None
            ),
            "event_kind": pt.event_kind,
        }
        for pt in sampled
    ]
    fills = [
        {
            "fill_id": f.fill_id,
            "timestamp_ms": int(f.timestamp_ms),
            "side": f.side,
            "price_ticks": int(f.price_ticks),
            "price": float(f.price),
            "size": int(f.size),
            "is_maker": bool(f.is_maker),
            "fee": float(f.fee),
        }
        for f in result.fills_by_agent.get(agent_id, [])
    ]
    violations = [
        {
            "timestamp_ms": int(v.timestamp_ms),
            "rule": v.rule,
            "action_taken": v.action_taken,
            "detail": v.detail,
        }
        for v in result.violations_by_agent.get(agent_id, [])
    ]
    ks_events = [ev for ev in result.kill_switch_events if ev.get("agent_id") == agent_id]

    return {
        "seed": int(result.seed),
        "regime": result.regime,
        "strategy": strategy,
        "agent_id": agent_id,
        "total_trace_points_raw": len(raw_traces),
        "metrics": asdict(metrics),
        "points": points,
        "fills": fills,
        "violations": violations,
        "kill_switch_events": ks_events,
    }


def _build_replay_payload(
    result: SimulationResult,
    agent_id: str,
    strategy: str,
    metrics: EpisodeMetrics,
) -> dict[str, Any]:
    """Convert SimulationResult ReplayFrames into a capped compact replay payload."""
    raw_frames = result.replay_frames
    sampled = _downsample_replay_frames(raw_frames, _MAX_REPLAY_FRAMES)
    frames_out = [
        {
            "seq": int(fr.seq),
            "timestamp_ms": int(fr.timestamp_ms),
            "event_type": fr.event_type,
            "bids": fr.bids,
            "asks": fr.asks,
            "last_trade": fr.last_trade,
            "agent_bid_ticks": (
                int(fr.agent_bid_ticks) if fr.agent_bid_ticks is not None else None
            ),
            "agent_ask_ticks": (
                int(fr.agent_ask_ticks) if fr.agent_ask_ticks is not None else None
            ),
            "agent_inventory": int(fr.agent_inventory),
            "agent_pnl": float(fr.agent_pnl),
        }
        for fr in sampled
    ]
    return {
        "seed": int(result.seed),
        "regime": result.regime,
        "strategy": strategy,
        "agent_id": agent_id,
        "tick_size": float(result.extra.get("tick_size", 0.01)),
        "total_frames_raw": len(raw_frames),
        "frame_count": len(frames_out),
        "metrics": asdict(metrics),
        "frames": frames_out,
    }


def _git_commit_hash(repo_root: Path) -> str:
    """Return current git HEAD commit hash or 'uncommitted' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
            if commit:
                return commit
    except (OSError, subprocess.SubprocessError):
        pass
    return "uncommitted"


def _write_episodes_csv(path: Path, rows: list[tuple[str, EpisodeMetrics]]) -> None:
    """Write episode-level metrics table to CSV with deterministic column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "seed",
        "regime",
        "strategy",
        "agent_id",
        "total_pnl",
        "total_volume",
        "fill_count",
        "pnl_per_unit_volume",
        "sharpe_ratio",
        "max_drawdown",
        "fill_rate",
        "spread_capture",
        "adverse_selection_cost",
        "markout_100ms",
        "markout_1000ms",
        "markout_10000ms",
        "inventory_mean",
        "inventory_std",
        "inventory_min",
        "inventory_max",
        "inventory_p95_abs",
        "latency_p50_us",
        "latency_p95_us",
        "latency_p99_us",
        "risk_violations",
        "kill_switch_triggered",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for split_name, ep in rows:
            writer.writerow(
                {
                    "split": split_name,
                    "seed": int(ep.seed),
                    "regime": ep.regime,
                    "strategy": ep.strategy,
                    "agent_id": ep.agent_id,
                    "total_pnl": float(ep.total_pnl),
                    "total_volume": int(ep.total_volume),
                    "fill_count": int(ep.fill_count),
                    "pnl_per_unit_volume": float(ep.pnl_per_unit_volume),
                    "sharpe_ratio": float(ep.sharpe_ratio),
                    "max_drawdown": float(ep.max_drawdown),
                    "fill_rate": float(ep.fill_rate),
                    "spread_capture": float(ep.spread_capture),
                    "adverse_selection_cost": float(ep.adverse_selection_cost),
                    "markout_100ms": float(ep.markouts.get(100, 0.0)),
                    "markout_1000ms": float(ep.markouts.get(1000, 0.0)),
                    "markout_10000ms": float(ep.markouts.get(10000, 0.0)),
                    "inventory_mean": float(ep.inventory_mean),
                    "inventory_std": float(ep.inventory_std),
                    "inventory_min": int(ep.inventory_min),
                    "inventory_max": int(ep.inventory_max),
                    "inventory_p95_abs": float(ep.inventory_p95_abs),
                    "latency_p50_us": float(ep.latency_p50_us),
                    "latency_p95_us": float(ep.latency_p95_us),
                    "latency_p99_us": float(ep.latency_p99_us),
                    "risk_violations": int(ep.risk_violations),
                    "kill_switch_triggered": bool(ep.kill_switch_triggered),
                }
            )


def calibrate_toxicity_threshold(
    config: dict[str, Any],
    train_seeds: list[int],
    regimes: list[str],
    candidate_thresholds: list[float] | None = None,
    max_workers: int | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Sweep toxicity_threshold strictly on train_seeds and return calibration diagnostics."""
    train_list = [int(s) for s in train_seeds]
    test_seeds = [int(s) for s in config["splits_and_evaluation"]["test_seeds"]]
    assert set(train_list).isdisjoint(set(test_seeds)), (
        "Data leakage detected: train_seeds and test_seeds must be strictly disjoint"
    )
    if not train_list:
        raise ValueError("calibrate_toxicity_threshold requires non-empty train_seeds")
    if not regimes:
        raise ValueError("calibrate_toxicity_threshold requires non-empty regimes")

    prev_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.ERROR)
    try:
        cfg_grid = config["splits_and_evaluation"].get("calibration_threshold_grid")
        candidates = (
            [float(t) for t in candidate_thresholds]
            if candidate_thresholds is not None
            else ([float(t) for t in cfg_grid] if cfg_grid else list(_DEFAULT_THRESHOLD_GRID))
        )
        markout_horizons_ms = [int(h) for h in config["simulation_horizon"]["markout_horizons_ms"]]
        workers = (
            max_workers
            if max_workers is not None
            else min(8, max(1, (os.cpu_count() or 1)))
        )

        tasks: list[tuple[Any, ...]] = []
        for th in candidates:
            for regime in regimes:
                for seed in train_list:
                    tasks.append(
                        (
                            "toxicity_aware",
                            seed,
                            regime,
                            None,
                            config,
                            {"toxicity_threshold": th},
                            markout_horizons_ms,
                            False,
                            False,
                            False,
                        )
                    )

        outputs = _execute_tasks(tasks, max_workers=workers)

        grouped: dict[float, dict[str, list[EpisodeMetrics]]] = {
            th: {r: [] for r in regimes} for th in candidates
        }
        idx = 0
        for th in candidates:
            for regime in regimes:
                for _seed in train_list:
                    grouped[th][regime].append(outputs[idx]["metrics"])
                    idx += 1

        sweep_results: list[dict[str, Any]] = []

        for th in candidates:
            all_eps: list[EpisodeMetrics] = []
            by_regime: dict[str, dict[str, Any]] = {}
            for regime in regimes:
                eps = grouped[th][regime]
                all_eps.extend(eps)
                by_regime[regime] = {
                    "mean_pnl": float(np.mean([e.total_pnl for e in eps])),
                    "mean_sharpe": float(np.mean([e.sharpe_ratio for e in eps])),
                    "kill_switch_count": int(sum(1 for e in eps if e.kill_switch_triggered)),
                }

            mean_pnl = float(np.mean([e.total_pnl for e in all_eps]))
            mean_sharpe = float(np.mean([e.sharpe_ratio for e in all_eps]))
            tox_vol_eps = [
                e for r in ("toxic_heavy", "volatile") if r in grouped[th] for e in grouped[th][r]
            ]
            if not tox_vol_eps:
                tox_vol_eps = all_eps
            tox_vol_pnl = float(np.mean([e.total_pnl for e in tox_vol_eps]))
            tox_vol_sharpe = float(np.mean([e.sharpe_ratio for e in tox_vol_eps]))
            ks_count = int(sum(1 for e in all_eps if e.kill_switch_triggered))

            sweep_results.append(
                {
                    "threshold": float(th),
                    "mean_pnl": mean_pnl,
                    "mean_sharpe": mean_sharpe,
                    "toxic_volatile_mean_pnl": tox_vol_pnl,
                    "toxic_volatile_mean_sharpe": tox_vol_sharpe,
                    "kill_switch_count": ks_count,
                    "by_regime": by_regime,
                }
            )

        pnls_arr = np.asarray([float(r["mean_pnl"]) for r in sweep_results], dtype=float)
        sharpes_arr = np.asarray([float(r["mean_sharpe"]) for r in sweep_results], dtype=float)
        pnl_std = float(np.std(pnls_arr)) if len(pnls_arr) > 1 else 0.0
        sharpe_std = float(np.std(sharpes_arr)) if len(sharpes_arr) > 1 else 0.0
        pnl_mean_all = float(np.mean(pnls_arr))
        sharpe_mean_all = float(np.mean(sharpes_arr))

        best_th = candidates[0]
        best_key = (-float("inf"), -float("inf"), -float("inf"))
        for row in sweep_results:
            z_pnl = (float(row["mean_pnl"]) - pnl_mean_all) / pnl_std if pnl_std > 1e-12 else 0.0
            z_sh = (
                (float(row["mean_sharpe"]) - sharpe_mean_all) / sharpe_std
                if sharpe_std > 1e-12
                else 0.0
            )
            composite = 0.6 * z_pnl + 0.4 * z_sh
            row["score"] = float(composite)
            key = (round(composite, 6), round(float(row["mean_pnl"]), 6), round(float(row["mean_sharpe"]), 6))
            if key > best_key:
                best_key = key
                best_th = float(row["threshold"])

        cal_tasks = [
            (
                "toxicity_aware",
                seed,
                regime,
                None,
                config,
                {"toxicity_threshold": best_th},
                markout_horizons_ms,
                True,
                False,
                False,
            )
            for regime in regimes
            for seed in train_list
        ]
        cal_outputs = _execute_tasks(cal_tasks, max_workers=workers)
        best_results = [item["cal_result"] for item in cal_outputs]
        best_metrics = [item["metrics"] for item in cal_outputs]

        ref_horizon = 1000 if 1000 in markout_horizons_ms else max(markout_horizons_ms)
        train_calibration = compute_toxicity_calibration(
            best_results,
            agent_id="toxicity_aware",
            horizon_ms=ref_horizon,
            n_bins=10,
        )

        payload: dict[str, Any] = {
            "last_updated": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "best_threshold": float(best_th),
            "selection_criterion": "0.6*z(mean_pnl) + 0.4*z(mean_sharpe) across train_seeds",
            "train_seeds": train_list,
            "regimes": list(regimes),
            "candidate_thresholds": candidates,
            "sweep_results": sweep_results,
            "train_calibration": train_calibration,
            "best_train_episode_count": len(best_metrics),
            "split_info": {
                "train_seeds": train_list,
                "test_seeds": test_seeds,
                "n_train_seeds": len(train_list),
                "n_test_seeds": len(test_seeds),
                "disjoint": True,
                "regimes": list(regimes),
            },
        }
        if output_dir is not None:
            write_json(Path(output_dir) / "calibration.json", payload, indent=2)
        return payload
    finally:
        logging.getLogger().setLevel(prev_level)


def apply_calibration_to_assumptions(
    calibration_path: Path | str,
    assumptions_path: Path | str | None = None,
) -> float:
    """Update strategy_defaults.toxicity_aware.toxicity_threshold in assumptions.yaml."""
    cal_data = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    best_th = float(cal_data["best_threshold"])
    target = Path(assumptions_path) if assumptions_path is not None else DEFAULT_ASSUMPTIONS_PATH
    text = target.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"(^\s*toxicity_threshold:\s*)([0-9]+(?:\.[0-9]+)?)",
        rf"\g<1>{best_th:.2f}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f"Could not locate toxicity_threshold in {target}")
    target.write_text(updated, encoding="utf-8")
    return best_th


def _compute_overall_leaderboard(
    test_episodes: list[EpisodeMetrics],
    strategies: list[str],
    regimes: list[str],
    n_resamples: int,
    confidence: float,
) -> list[dict[str, Any]]:
    """Aggregate strategy performance across primary evaluation regimes on held-out seeds."""
    core_regimes: list[str] = [
        r for r in ("calm", "volatile", "toxic_heavy") if r in regimes
    ]
    if not core_regimes:
        core_regimes = list(regimes)

    rows: list[dict[str, Any]] = []
    for strat in strategies:
        core_eps = [
            ep for ep in test_episodes if ep.strategy == strat and ep.regime in core_regimes
        ]
        all_eps = [ep for ep in test_episodes if ep.strategy == strat]
        tox_eps = [ep for ep in test_episodes if ep.strategy == strat and ep.regime == "toxic_heavy"]
        no_inf_eps = [
            ep for ep in test_episodes if ep.strategy == strat and ep.regime == "no_informed"
        ]

        core_agg = aggregate_strategy_metrics(
            core_eps, n_resamples=n_resamples, confidence=confidence
        )
        rows.append(
            {
                "strategy": strat,
                "n_core_episodes": len(core_eps),
                "n_total_episodes": len(all_eps),
                "core_mean_pnl": float(core_agg["total_pnl"]["mean"]) if core_eps else 0.0,
                "core_pnl_ci_low": float(core_agg["total_pnl"]["ci_low"]) if core_eps else 0.0,
                "core_pnl_ci_high": float(core_agg["total_pnl"]["ci_high"]) if core_eps else 0.0,
                "core_mean_sharpe": float(core_agg["sharpe_ratio"]["mean"]) if core_eps else 0.0,
                "core_mean_max_drawdown": (
                    float(core_agg["max_drawdown"]["mean"]) if core_eps else 0.0
                ),
                "core_mean_adverse_selection": (
                    float(core_agg["adverse_selection_cost"]["mean"]) if core_eps else 0.0
                ),
                "core_mean_spread_capture": (
                    float(core_agg["spread_capture"]["mean"]) if core_eps else 0.0
                ),
                "core_kill_switch_count": int(core_agg.get("kill_switch_count", 0)),
                "toxic_heavy_mean_pnl": (
                    float(np.mean([e.total_pnl for e in tox_eps])) if tox_eps else 0.0
                ),
                "no_informed_mean_pnl": (
                    float(np.mean([e.total_pnl for e in no_inf_eps])) if no_inf_eps else 0.0
                ),
            }
        )

    rows.sort(
        key=lambda r: (
            -float(r["core_mean_pnl"]),
            -float(r["core_mean_sharpe"]),
            str(r["strategy"]),
        )
    )
    for rank_idx, row in enumerate(rows, start=1):
        row["rank"] = rank_idx
    return rows


def _build_train_vs_test_table(
    train_episodes: list[EpisodeMetrics],
    test_episodes: list[EpisodeMetrics],
    strategies: list[str],
    regimes: list[str],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compare mean PnL and Sharpe between train_seeds and held-out test_seeds."""
    table: dict[str, dict[str, dict[str, float]]] = {}
    for strat in strategies:
        table[strat] = {}
        for regime in regimes:
            tr = [e for e in train_episodes if e.strategy == strat and e.regime == regime]
            te = [e for e in test_episodes if e.strategy == strat and e.regime == regime]
            tr_pnl = float(np.mean([e.total_pnl for e in tr])) if tr else 0.0
            te_pnl = float(np.mean([e.total_pnl for e in te])) if te else 0.0
            tr_sh = float(np.mean([e.sharpe_ratio for e in tr])) if tr else 0.0
            te_sh = float(np.mean([e.sharpe_ratio for e in te])) if te else 0.0
            table[strat][regime] = {
                "train_mean_pnl": tr_pnl,
                "test_mean_pnl": te_pnl,
                "pnl_generalization_gap": te_pnl - tr_pnl,
                "train_mean_sharpe": tr_sh,
                "test_mean_sharpe": te_sh,
                "sharpe_generalization_gap": te_sh - tr_sh,
            }
    return table


def _run_sensitivity_suite(
    config_path: Path | None,
    calibrated_threshold: float,
    strategies: list[str],
    sens_seeds: list[int],
    sens_regimes: list[str],
    baseline_test_episodes: list[EpisodeMetrics],
    markout_horizons_ms: list[int],
    n_resamples: int,
    confidence: float,
    workers: int,
) -> dict[str, Any]:
    """Evaluate all sensitivity sets against baseline on identical held-out seeds."""
    base_cfg = load_config(config_path)
    sens_defs = base_cfg.get("sensitivity_sets", {})

    baseline_by_reg: dict[str, dict[str, dict[str, Any]]] = {}
    for regime in sens_regimes:
        baseline_by_reg[regime] = {}
        for strat in strategies:
            eps = [
                ep
                for ep in baseline_test_episodes
                if ep.regime == regime and ep.strategy == strat and ep.seed in set(sens_seeds)
            ]
            baseline_by_reg[regime][strat] = aggregate_strategy_metrics(
                eps, n_resamples=n_resamples, confidence=confidence
            )

    tasks: list[tuple[Any, ...]] = []
    sens_cfg_map: dict[str, dict[str, Any]] = {}
    for sens_name in sens_defs:
        scfg = load_config(config_path, sensitivity=sens_name)
        scfg["strategy_defaults"]["toxicity_aware"]["toxicity_threshold"] = calibrated_threshold
        sens_cfg_map[sens_name] = scfg
        for regime in sens_regimes:
            for strat in strategies:
                for seed in sens_seeds:
                    tasks.append(
                        (
                            strat,
                            seed,
                            regime,
                            sens_name,
                            scfg,
                            None,
                            markout_horizons_ms,
                            False,
                            False,
                            False,
                        )
                    )

    outputs = _execute_tasks(tasks, max_workers=workers)
    eps_by_key: dict[tuple[str, str, str], list[EpisodeMetrics]] = {}
    for item in outputs:
        key = (str(item["sensitivity"]), str(item["regime"]), str(item["strategy"]))
        eps_by_key.setdefault(key, []).append(item["metrics"])

    sets_out: dict[str, Any] = {}
    for sens_name, sens_meta in sens_defs.items():
        scfg = sens_cfg_map[sens_name]
        reg_map: dict[str, dict[str, Any]] = {}
        for regime in sens_regimes:
            reg_map[regime] = {}
            for strat in strategies:
                eps = eps_by_key.get((sens_name, regime, strat), [])
                agg = aggregate_strategy_metrics(
                    eps, n_resamples=n_resamples, confidence=confidence
                )
                base_agg = baseline_by_reg[regime][strat]
                agg["delta_mean_pnl"] = float(
                    agg["total_pnl"]["mean"] - base_agg["total_pnl"]["mean"]
                )
                agg["delta_sharpe_ratio"] = float(
                    agg["sharpe_ratio"]["mean"] - base_agg["sharpe_ratio"]["mean"]
                )
                reg_map[regime][strat] = agg

        sets_out[sens_name] = {
            "description": sens_meta.get("description", ""),
            "overrides": sens_meta.get("overrides", {}),
            "config_hash": config_hash(scfg),
            "regimes": reg_map,
        }

    return {
        "last_updated": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "calibrated_threshold": float(calibrated_threshold),
        "seeds": sens_seeds,
        "regimes": sens_regimes,
        "strategies": strategies,
        "baseline": baseline_by_reg,
        "sets": sets_out,
    }


def run_benchmark(
    config_path: Path | None = None,
    output_dir: Path | str = "outputs",
    quick: bool = False,
) -> dict[str, Any]:
    """Run full calibration, held-out evaluation, sensitivity, replay, and tournament suite."""
    t_start = time.perf_counter()
    prev_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.ERROR)

    try:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        repo_root = Path(__file__).resolve().parents[2]

        raw_assumptions = load_raw_assumptions(config_path)
        base_config = load_config(config_path)
        splits = base_config["splits_and_evaluation"]
        all_train_seeds = [int(s) for s in splits["train_seeds"]]
        all_test_seeds = [int(s) for s in splits["test_seeds"]]
        assert set(all_train_seeds).isdisjoint(set(all_test_seeds)), (
            "Data leakage detected: train_seeds and test_seeds must be strictly disjoint"
        )

        strategies = list_strategies()
        available_regimes = list(base_config["price_and_flow_regimes"].keys())
        eval_regimes: list[str] = [
            r
            for r in ("calm", "volatile", "toxic_heavy", "no_informed")
            if r in available_regimes
        ]
        cal_regimes: list[str] = [
            r for r in ("calm", "volatile", "toxic_heavy") if r in eval_regimes
        ]
        markout_horizons_ms = [
            int(h) for h in base_config["simulation_horizon"]["markout_horizons_ms"]
        ]
        confidence = float(splits.get("confidence_level", 0.95))
        workers = min(8, max(1, (os.cpu_count() or 1)))

        threshold_grid = [
            float(t)
            for t in splits.get("calibration_threshold_grid", _DEFAULT_THRESHOLD_GRID)
        ]
        sens_regimes: list[str]
        if quick:
            train_seeds = all_train_seeds[:6]
            test_seeds = all_test_seeds[:8]
            sens_seeds = test_seeds[:5]
            sens_regimes = [r for r in ("calm", "toxic_heavy") if r in eval_regimes]
            tourney_seeds = [int(s) for s in base_config["tournament"]["seeds"][:5]]
            trace_seeds = test_seeds[:2]
            n_resamples = min(500, int(splits.get("bootstrap_samples", 1000)))
        else:
            train_seeds = all_train_seeds
            test_seeds = all_test_seeds
            sens_seeds = test_seeds
            sens_regimes = list(cal_regimes)
            tourney_seeds = [int(s) for s in base_config["tournament"]["seeds"]]
            trace_seeds = test_seeds[:3]
            n_resamples = int(splits.get("bootstrap_samples", 1000))

        tourney_regimes = [str(r) for r in base_config["tournament"]["regimes"]]
        sample_seed = int(splits.get("sample_run_seed", test_seeds[0]))
        if sample_seed not in test_seeds:
            sample_seed = test_seeds[0]
        replay_regimes = [r for r in ("calm", "toxic_heavy") if r in eval_regimes]
        replay_strategies = [
            s for s in ("avellaneda_stoikov", "toxicity_aware") if s in strategies
        ]

        # 1. Read committed toxicity_threshold from assumptions.yaml; never recalibrate during run/bench.
        best_threshold = float(
            base_config["strategy_defaults"]["toxicity_aware"]["toxicity_threshold"]
        )
        calibrated_config = copy.deepcopy(base_config)
        cal_file = out_dir / "calibration.json"
        if cal_file.exists():
            calibration_info: dict[str, Any] = json.loads(cal_file.read_text(encoding="utf-8"))
        else:
            calibration_info = {
                "best_threshold": best_threshold,
                "selection_criterion": "committed in assumptions.yaml",
                "train_seeds": train_seeds,
                "regimes": list(cal_regimes),
                "candidate_thresholds": threshold_grid,
                "sweep_results": [],
                "train_calibration": {},
                "split_info": {
                    "train_seeds": train_seeds,
                    "test_seeds": test_seeds,
                    "n_train_seeds": len(train_seeds),
                    "n_test_seeds": len(test_seeds),
                    "disjoint": True,
                    "regimes": list(cal_regimes),
                },
            }

        # 2. Evaluate all strategies on train_seeds for generalization diagnostics.
        train_tasks: list[tuple[Any, ...]] = [
            (
                strat,
                seed,
                regime,
                None,
                calibrated_config,
                None,
                markout_horizons_ms,
                strat == "toxicity_aware",
                False,
                False,
            )
            for regime in cal_regimes
            for strat in strategies
            for seed in train_seeds
        ]
        train_outputs = _execute_tasks(train_tasks, max_workers=workers)
        train_episodes: list[EpisodeMetrics] = [item["metrics"] for item in train_outputs]
        if not calibration_info.get("train_calibration"):
            train_tox_results = [
                item["cal_result"]
                for item in train_outputs
                if item.get("cal_result") is not None
            ]
            ref_h = 1000 if 1000 in markout_horizons_ms else max(markout_horizons_ms)
            calibration_info["train_calibration"] = compute_toxicity_calibration(
                train_tox_results,
                agent_id="toxicity_aware",
                horizon_ms=ref_h,
                n_bins=10,
            )

        # 3. Evaluate all strategies on held-out test_seeds across all 4 regimes.
        trace_seed_set = set(trace_seeds)
        replay_pairs = {(r, s) for r in replay_regimes for s in replay_strategies}
        test_tasks: list[tuple[Any, ...]] = []
        for regime in eval_regimes:
            for strat in strategies:
                for seed in test_seeds:
                    keep_cal = strat == "toxicity_aware" and regime in cal_regimes
                    keep_trace = seed in trace_seed_set
                    keep_replay = seed == sample_seed and (regime, strat) in replay_pairs
                    test_tasks.append(
                        (
                            strat,
                            seed,
                            regime,
                            None,
                            calibrated_config,
                            None,
                            markout_horizons_ms,
                            keep_cal,
                            keep_trace,
                            keep_replay,
                        )
                    )

        test_outputs = _execute_tasks(test_tasks, max_workers=workers)
        test_episodes: list[EpisodeMetrics] = []
        test_cal_results: list[SimulationResult] = []
        traces_by_reg: dict[str, dict[str, dict[str, Any]]] = {r: {} for r in eval_regimes}
        replays_by_reg: dict[str, dict[str, Any]] = {r: {} for r in replay_regimes}

        for item in test_outputs:
            ep: EpisodeMetrics = item["metrics"]
            test_episodes.append(ep)
            if "cal_result" in item:
                test_cal_results.append(item["cal_result"])
            if "trace_payload" in item:
                seed_key = str(ep.seed)
                traces_by_reg[ep.regime].setdefault(seed_key, {})[ep.strategy] = item[
                    "trace_payload"
                ]
            if "replay_payload" in item:
                replays_by_reg[ep.regime][ep.strategy] = item["replay_payload"]

        ref_horizon = 1000 if 1000 in markout_horizons_ms else max(markout_horizons_ms)
        test_calibration = compute_toxicity_calibration(
            test_cal_results,
            agent_id="toxicity_aware",
            horizon_ms=ref_horizon,
            n_bins=10,
        )

        # 4. Aggregate held-out test metrics with bootstrap CIs.
        aggregates: dict[str, dict[str, Any]] = {}
        for regime in eval_regimes:
            aggregates[regime] = {}
            for strat in strategies:
                eps = [
                    ep for ep in test_episodes if ep.regime == regime and ep.strategy == strat
                ]
                aggregates[regime][strat] = aggregate_strategy_metrics(
                    eps, n_resamples=n_resamples, confidence=confidence
                )

        overall_leaderboard = _compute_overall_leaderboard(
            test_episodes=test_episodes,
            strategies=strategies,
            regimes=eval_regimes,
            n_resamples=n_resamples,
            confidence=confidence,
        )
        train_vs_test = _build_train_vs_test_table(
            train_episodes=train_episodes,
            test_episodes=test_episodes,
            strategies=strategies,
            regimes=cal_regimes,
        )

        # 5. Run sensitivity sets on held-out seeds.
        sensitivity_payload = _run_sensitivity_suite(
            config_path=config_path,
            calibrated_threshold=best_threshold,
            strategies=strategies,
            sens_seeds=sens_seeds,
            sens_regimes=sens_regimes,
            baseline_test_episodes=test_episodes,
            markout_horizons_ms=markout_horizons_ms,
            n_resamples=n_resamples,
            confidence=confidence,
            workers=workers,
        )

        # 6. Run simultaneous multi-agent tournament.
        tournament_payload = run_tournament(
            strategies=strategies,
            config=calibrated_config,
            seeds=tourney_seeds,
            regimes=tourney_regimes,
            output_dir=out_dir,
        )

        # 7. Write all output artifacts cleanly.
        now_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        cfg_digest = config_hash(calibrated_config)

        csv_rows: list[tuple[str, EpisodeMetrics]] = [
            ("test", ep) for ep in test_episodes
        ] + [("train", ep) for ep in train_episodes]
        _write_episodes_csv(out_dir / "episodes.csv", csv_rows)

        write_json(out_dir / "sensitivity.json", sensitivity_payload, indent=2)

        traces_payload = {
            "last_updated": now_utc,
            "config_hash": cfg_digest,
            "trace_seeds": trace_seeds,
            "regimes": eval_regimes,
            "strategies": strategies,
            "traces": traces_by_reg,
        }
        write_json(out_dir / "traces.json", traces_payload, indent=None)

        replay_payload = {
            "last_updated": now_utc,
            "config_hash": cfg_digest,
            "sample_seed": sample_seed,
            "regimes": replay_regimes,
            "strategies": replay_strategies,
            "max_frames_per_episode": _MAX_REPLAY_FRAMES,
            "replays": replays_by_reg,
        }
        write_json(out_dir / "replay.json", replay_payload, indent=None)

        summary_payload: dict[str, Any] = {
            "last_updated": now_utc,
            "git_commit": _git_commit_hash(repo_root),
            "quick_mode": bool(quick),
            "mode_label": "quick (fewer seeds, same threshold & grid)" if quick else "full",
            "threshold_source": "assumptions.yaml",
            "config_hash": cfg_digest,
            "runtime_seconds": float(time.perf_counter() - t_start),
            "strategies": strategies,
            "regimes": eval_regimes,
            "calibrated_threshold": best_threshold,
            "split_info": {
                "train_seeds": train_seeds,
                "test_seeds": test_seeds,
                "trace_seeds": trace_seeds,
                "sample_run_seed": sample_seed,
                "sample_run_regime": str(splits.get("sample_run_regime", "calm")),
                "disjoint": True,
                "bootstrap_samples": n_resamples,
                "confidence_level": confidence,
            },
            "calibration": {
                **calibration_info,
                "test_calibration": test_calibration,
            },
            "overall_leaderboard": overall_leaderboard,
            "aggregates": aggregates,
            "train_vs_test_generalization": train_vs_test,
            "tournament_summary": {
                "n_matches": tournament_payload["n_matches"],
                "leaderboard": tournament_payload["leaderboard"],
            },
            "assumptions_metadata": raw_assumptions,
            "artifacts": {
                "summary": "summary.json",
                "episodes": "episodes.csv",
                "sensitivity": "sensitivity.json",
                "traces": "traces.json",
                "replay": "replay.json",
                "tournament": "tournament.json",
            },
        }
        write_json(out_dir / "summary.json", summary_payload, indent=2)
        return summary_payload
    finally:
        logging.getLogger().setLevel(prev_level)
