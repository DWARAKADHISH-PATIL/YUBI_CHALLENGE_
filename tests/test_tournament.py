"""Unit and integration tests for tournament runner, benchmark calibration, and CLI."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from pathlib import Path

import pytest

from src.cli import create_ui_server, resolve_safe_asset_path
from src.sim.config import load_config
from src.tournament.benchmark import calibrate_toxicity_threshold, run_benchmark
from src.tournament.runner import run_tournament


def test_tournament_determinism_and_h2h_symmetry(tmp_path: Path) -> None:
    """Verify simultaneous tournament runs deterministically and produces symmetric H2H records."""
    cfg = load_config()
    strategies = ["naive_mid", "fixed_spread", "avellaneda_stoikov", "toxicity_aware"]
    res1 = run_tournament(
        strategies=strategies,
        config=cfg,
        seeds=[1000, 1001],
        regimes=["calm", "toxic_heavy"],
        output_dir=tmp_path,
    )
    res2 = run_tournament(
        strategies=strategies,
        config=cfg,
        seeds=[1000, 1001],
        regimes=["calm", "toxic_heavy"],
        output_dir=None,
    )

    assert (tmp_path / "tournament.json").exists()
    assert res1["n_matches"] == 4
    assert len(res1["leaderboard"]) == 4

    lb1 = [(r["strategy"], r["points"], round(r["mean_pnl"], 8)) for r in res1["leaderboard"]]
    lb2 = [(r["strategy"], r["points"], round(r["mean_pnl"], 8)) for r in res2["leaderboard"]]
    assert lb1 == lb2

    # H2H symmetry: A's W-L-T vs B equals B's L-W-T vs A.
    h2h_by_strat = {r["strategy"]: r["h2h_record"] for r in res1["leaderboard"]}
    for a in strategies:
        for b in strategies:
            if a == b:
                continue
            wa, la, ta = (int(x) for x in h2h_by_strat[a][b].split("-"))
            wb, lb, tb = (int(x) for x in h2h_by_strat[b][a].split("-"))
            assert wa == lb and la == wb and ta == tb
            assert wa + la + ta == 4


def test_calibration_disjoint_split_enforcement() -> None:
    """Verify calibration stays strictly on train split and validates disjoint seed splits."""
    cfg = load_config()
    cal = calibrate_toxicity_threshold(
        cfg,
        train_seeds=[0, 1],
        regimes=["calm", "toxic_heavy"],
        candidate_thresholds=[0.35, 0.45],
        max_workers=1,
    )
    assert cal["best_threshold"] in (0.35, 0.45)
    assert cal["split_info"]["disjoint"] is True

    # Overlapping train/test seeds must fail disjointness guard.
    bad_cfg = load_config()
    bad_cfg["splits_and_evaluation"]["test_seeds"] = [0, 1001]
    with pytest.raises(AssertionError, match="disjoint"):
        calibrate_toxicity_threshold(
            bad_cfg,
            train_seeds=[0, 1],
            regimes=["calm"],
            candidate_thresholds=[0.35, 0.45],
            max_workers=1,
        )


def test_calibration_writes_json_and_excludes_test_seeds(tmp_path: Path) -> None:
    """Verify calibration writes outputs/calibration.json and never includes test_seeds."""
    cfg = load_config()
    train_seeds = [int(s) for s in cfg["splits_and_evaluation"]["train_seeds"][:5]]
    test_seeds = {int(s) for s in cfg["splits_and_evaluation"]["test_seeds"]}

    cal = calibrate_toxicity_threshold(
        cfg,
        train_seeds=train_seeds,
        regimes=["calm", "toxic_heavy"],
        output_dir=tmp_path,
        max_workers=1,
    )
    cal_file = tmp_path / "calibration.json"
    assert cal_file.exists()
    loaded = json.loads(cal_file.read_text(encoding="utf-8"))
    assert loaded["best_threshold"] == cal["best_threshold"]
    assert loaded["candidate_thresholds"] == cal["candidate_thresholds"]
    assert set(loaded["train_seeds"]).isdisjoint(test_seeds)
    assert set(loaded["split_info"]["train_seeds"]).isdisjoint(test_seeds)
    for ts in range(1000, 1025):
        assert ts not in loaded["train_seeds"]
        assert ts not in loaded["split_info"]["train_seeds"]


def test_run_does_not_change_threshold(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `run --quick` uses assumptions.yaml threshold and never modifies calibration.json."""
    from src.cli import main as cli_main

    cfg = load_config()
    expected_th = float(cfg["strategy_defaults"]["toxicity_aware"]["toxicity_threshold"])

    rc = cli_main(["run", "--quick", "--output-dir", str(tmp_path)])
    assert rc == 0
    out_lines = capsys.readouterr().out.strip().splitlines()
    assert out_lines
    assert f"threshold={expected_th:.2f} source=assumptions.yaml" in out_lines[0]
    assert not (tmp_path / "calibration.json").exists()


def test_compare_json_trees_tolerance_and_mismatch() -> None:
    """Verify deterministic JSON tree comparison catches mismatches outside 1e-9."""
    from src.cli import _compare_json_trees

    a = {"x": 1.0, "nested": {"y": 2.5}, "last_updated": "t1"}
    b = {"x": 1.0 + 1e-11, "nested": {"y": 2.5}, "last_updated": "t2"}
    assert _compare_json_trees(a, b, tol=1e-9) == []

    c = {"x": 1.0 + 1e-5, "nested": {"y": 2.5}}
    mismatches = _compare_json_trees(a, c, tol=1e-9)
    assert len(mismatches) == 1
    assert "x" in mismatches[0]




def test_quick_benchmark_end_to_end(tmp_path: Path) -> None:
    """Verify quick benchmark produces all required schema-valid output files."""
    summary = run_benchmark(output_dir=tmp_path, quick=True)
    for fname in (
        "summary.json",
        "episodes.csv",
        "sensitivity.json",
        "traces.json",
        "replay.json",
        "tournament.json",
    ):
        assert (tmp_path / fname).exists(), f"Missing output file: {fname}"

    loaded = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert loaded["config_hash"] == summary["config_hash"]
    assert "no_informed" in loaded["aggregates"]
    assert "toxicity_aware" in loaded["aggregates"]["toxic_heavy"]


def test_ui_server_routing_and_traversal_protection(tmp_path: Path) -> None:
    """Verify static UI server resolves assets safely and blocks path traversal."""
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    (out_dir / "summary.json").write_text('{"ok": true}', encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    ui_dir = repo_root / "ui"

    # Path traversal check at helper level
    p1, s1 = resolve_safe_asset_path("/outputs/../assumptions.yaml", ui_dir, out_dir, repo_root)
    assert p1 is None and s1 == HTTPStatus.FORBIDDEN
    p2, s2 = resolve_safe_asset_path("/../etc/passwd", ui_dir, out_dir, repo_root)
    assert p2 is None and s2 == HTTPStatus.FORBIDDEN

    server = create_ui_server(host="127.0.0.1", port=0, output_dir=out_dir)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/outputs/summary.json", timeout=5) as r:
            assert r.status == 200
            assert json.loads(r.read().decode("utf-8")) == {"ok": True}

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/assumptions.yaml", timeout=5) as r:
            assert r.status == 200

        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/outputs/missing.json", timeout=5)
        assert exc_404.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
