"""Multi-agent simultaneous LOB tournament runner and scoring engine."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

import src.sim.engine as _sim_engine
from src.agents.registry import create_agent
from src.metrics.analytics import EpisodeMetrics, compute_episode_metrics
from src.sim.config import config_hash
from src.sim.models import SimulationResult

_MATCH_POINTS: tuple[int, ...] = (3, 2, 1)
_TIE_EPS: float = 1e-9


def sanitize_json(value: Any) -> Any:
    """Recursively convert numpy types to clean Python primitives and reject NaN/Inf."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {fval}")
        return fval
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [sanitize_json(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    raise TypeError(f"Unsupported type for JSON serialization: {type(value).__name__}")


def write_json(path: Path, payload: Any, indent: int | None = 2) -> None:
    """Serialize payload to JSON with strict finite-number checking."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json(payload)
    separators = (",", ":") if indent is None else (",", ": ")
    with path.open("w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=indent, separators=separators, allow_nan=False)


def compute_safe_episode_metrics(
    result: SimulationResult,
    agent_id: str,
    strategy: str,
    markout_horizons_ms: list[int],
) -> EpisodeMetrics:
    """Compute EpisodeMetrics with strict fill-to-trace PnL reconciliation."""
    return compute_episode_metrics(
        result=result,
        agent_id=agent_id,
        strategy=strategy,
        markout_horizons_ms=markout_horizons_ms,
        verify_reconciliation=True,
    )


def _update_h2h_counts(
    h2h: dict[str, dict[str, list[int]]],
    match_metrics: list[EpisodeMetrics],
) -> None:
    """Update pairwise [wins, losses, ties] counts from one simultaneous match."""
    n = len(match_metrics)
    for i in range(n):
        ep_a = match_metrics[i]
        for j in range(i + 1, n):
            ep_b = match_metrics[j]
            if math.isclose(ep_a.total_pnl, ep_b.total_pnl, rel_tol=0.0, abs_tol=_TIE_EPS):
                h2h[ep_a.strategy][ep_b.strategy][2] += 1
                h2h[ep_b.strategy][ep_a.strategy][2] += 1
            elif ep_a.total_pnl > ep_b.total_pnl:
                h2h[ep_a.strategy][ep_b.strategy][0] += 1
                h2h[ep_b.strategy][ep_a.strategy][1] += 1
            else:
                h2h[ep_b.strategy][ep_a.strategy][0] += 1
                h2h[ep_a.strategy][ep_b.strategy][1] += 1


def _build_regime_standings(
    strategies: list[str],
    regimes: list[str],
    regime_stats: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Build per-regime leaderboard tables sorted by points, mean PnL, and mean Sharpe."""
    by_regime: dict[str, list[dict[str, Any]]] = {}
    for regime in regimes:
        rows: list[dict[str, Any]] = []
        for strat in strategies:
            st = regime_stats[regime][strat]
            pnls = st["pnls"]
            sharpes = st["sharpes"]
            rows.append(
                {
                    "strategy": strat,
                    "points": int(st["points"]),
                    "wins": int(st["wins"]),
                    "matches": len(pnls),
                    "mean_pnl": float(np.mean(pnls)) if pnls else 0.0,
                    "mean_sharpe": float(np.mean(sharpes)) if sharpes else 0.0,
                }
            )
        rows.sort(
            key=lambda r: (
                -int(r["points"]),
                -float(r["mean_pnl"]),
                -float(r["mean_sharpe"]),
                str(r["strategy"]),
            )
        )
        for idx, row in enumerate(rows, start=1):
            row["rank"] = idx
        by_regime[regime] = rows
    return by_regime


def run_tournament(
    strategies: list[str],
    config: dict[str, Any],
    seeds: list[int] | None = None,
    regimes: list[str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Pit all strategies simultaneously on the same LOB across regimes and seeds."""
    if not strategies:
        raise ValueError("run_tournament requires at least one strategy")
    if len(set(strategies)) != len(strategies):
        raise ValueError(f"Duplicate strategies in tournament: {strategies}")

    tourney_cfg = config.get("tournament", {})
    eval_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(s) for s in tourney_cfg["seeds"]]
    )
    eval_regimes = (
        [str(r) for r in regimes]
        if regimes is not None
        else [str(r) for r in tourney_cfg["regimes"]]
    )
    markout_horizons_ms = [int(h) for h in config["simulation_horizon"]["markout_horizons_ms"]]

    agents = [
        create_agent(strategy, agent_id=f"mm_{strategy}", config=config)
        for strategy in strategies
    ]
    agent_id_by_strategy = {s: f"mm_{s}" for s in strategies}

    engine = _sim_engine.SimulationEngine(config)

    accum: dict[str, dict[str, Any]] = {
        s: {
            "points": 0,
            "wins": 0,
            "podiums": 0,
            "pnls": [],
            "sharpes": [],
            "volumes": [],
            "drawdowns": [],
            "kill_switches": 0,
        }
        for s in strategies
    }
    regime_stats: dict[str, dict[str, dict[str, Any]]] = {
        r: {s: {"points": 0, "wins": 0, "pnls": [], "sharpes": []} for s in strategies}
        for r in eval_regimes
    }
    h2h_counts: dict[str, dict[str, list[int]]] = {
        s: {opp: [0, 0, 0] for opp in strategies if opp != s} for s in strategies
    }
    matches: list[dict[str, Any]] = []

    for regime in eval_regimes:
        for seed in eval_seeds:
            result = engine.run_episode(agents, seed=seed, regime=regime)
            match_metrics = [
                compute_safe_episode_metrics(
                    result=result,
                    agent_id=agent_id_by_strategy[strat],
                    strategy=strat,
                    markout_horizons_ms=markout_horizons_ms,
                )
                for strat in strategies
            ]
            ordered = sorted(
                match_metrics,
                key=lambda ep: (-ep.total_pnl, -ep.sharpe_ratio, ep.strategy),
            )
            _update_h2h_counts(h2h_counts, ordered)

            standings: list[dict[str, Any]] = []
            for place_idx, ep in enumerate(ordered):
                pts = _MATCH_POINTS[place_idx] if place_idx < len(_MATCH_POINTS) else 0
                st = accum[ep.strategy]
                st["points"] += pts
                if place_idx == 0:
                    st["wins"] += 1
                    regime_stats[regime][ep.strategy]["wins"] += 1
                if place_idx < 3:
                    st["podiums"] += 1
                st["pnls"].append(float(ep.total_pnl))
                st["sharpes"].append(float(ep.sharpe_ratio))
                st["volumes"].append(int(ep.total_volume))
                st["drawdowns"].append(float(ep.max_drawdown))
                if ep.kill_switch_triggered:
                    st["kill_switches"] += 1

                reg_st = regime_stats[regime][ep.strategy]
                reg_st["points"] += pts
                reg_st["pnls"].append(float(ep.total_pnl))
                reg_st["sharpes"].append(float(ep.sharpe_ratio))

                standings.append(
                    {
                        "place": place_idx + 1,
                        "strategy": ep.strategy,
                        "agent_id": ep.agent_id,
                        "points": pts,
                        "total_pnl": float(ep.total_pnl),
                        "sharpe_ratio": float(ep.sharpe_ratio),
                        "total_volume": int(ep.total_volume),
                        "fill_count": int(ep.fill_count),
                        "max_drawdown": float(ep.max_drawdown),
                        "kill_switch_triggered": bool(ep.kill_switch_triggered),
                    }
                )

            matches.append(
                {
                    "regime": regime,
                    "seed": int(seed),
                    "total_events": int(result.total_events),
                    "standings": standings,
                }
            )

    leaderboard: list[dict[str, Any]] = []
    for strat in strategies:
        st = accum[strat]
        pnls = st["pnls"]
        sharpes = st["sharpes"]
        volumes = st["volumes"]
        drawdowns = st["drawdowns"]
        h2h_rec = {
            opp: f"{w}-{losses}-{ties}"
            for opp, (w, losses, ties) in h2h_counts[strat].items()
        }
        leaderboard.append(
            {
                "strategy": strat,
                "agent_id": agent_id_by_strategy[strat],
                "points": int(st["points"]),
                "matches": len(pnls),
                "wins": int(st["wins"]),
                "podiums": int(st["podiums"]),
                "total_pnl": float(sum(pnls)),
                "mean_pnl": float(np.mean(pnls)) if pnls else 0.0,
                "std_pnl": float(np.std(pnls, ddof=1)) if len(pnls) > 1 else 0.0,
                "mean_sharpe": float(np.mean(sharpes)) if sharpes else 0.0,
                "mean_max_drawdown": float(np.mean(drawdowns)) if drawdowns else 0.0,
                "mean_volume": float(np.mean(volumes)) if volumes else 0.0,
                "kill_switch_count": int(st["kill_switches"]),
                "h2h_record": h2h_rec,
            }
        )

    leaderboard.sort(
        key=lambda row: (
            -int(row["points"]),
            -float(row["mean_pnl"]),
            -float(row["mean_sharpe"]),
            str(row["strategy"]),
        )
    )
    for rank_idx, row in enumerate(leaderboard, start=1):
        row["rank"] = rank_idx

    h2h_matrix: dict[str, dict[str, dict[str, Any]]] = {
        s: {
            opp: {
                "wins": w,
                "losses": losses,
                "ties": ties,
                "record": f"{w}-{losses}-{ties}",
            }
            for opp, (w, losses, ties) in h2h_counts[s].items()
        }
        for s in strategies
    }

    payload: dict[str, Any] = {
        "last_updated": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "config_hash": config_hash(config),
        "protocol": tourney_cfg.get("protocol", {}),
        "strategies": list(strategies),
        "seeds": eval_seeds,
        "regimes": eval_regimes,
        "n_matches": len(matches),
        "leaderboard": leaderboard,
        "h2h_matrix": h2h_matrix,
        "by_regime": _build_regime_standings(strategies, eval_regimes, regime_stats),
        "matches": matches,
    }

    if output_dir is not None:
        write_json(Path(output_dir) / "tournament.json", payload, indent=2)

    return payload
