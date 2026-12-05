"""Command-line interface for running simulations, benchmarks, tournaments, and UI server."""

from __future__ import annotations

import argparse
import logging
import mimetypes
import posixpath
from collections.abc import Sequence
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from src.sim.config import load_config
from src.tournament.benchmark import (
    apply_calibration_to_assumptions,
    calibrate_toxicity_threshold,
    run_benchmark,
)
from src.tournament.runner import run_tournament

_REPO_ROOT = Path(__file__).resolve().parents[1]

_EXTRA_MIME_TYPES: dict[str, str] = {
    ".css": "text/css; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".yaml": "text/yaml; charset=utf-8",
    ".yml": "text/yaml; charset=utf-8",
}


def _guess_content_type(path: Path) -> str:
    """Return an explicit MIME content-type for static and data assets."""
    ext = path.suffix.lower()
    if ext in _EXTRA_MIME_TYPES:
        return _EXTRA_MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def resolve_safe_asset_path(
    url_path: str,
    ui_dir: Path,
    output_dir: Path,
    repo_root: Path,
) -> tuple[Path | None, HTTPStatus]:
    """Safely map a request URL path to a read-only local file, blocking traversal."""
    decoded = unquote(url_path)
    if "\x00" in decoded or "\\" in decoded:
        return None, HTTPStatus.FORBIDDEN

    raw_parts = [p for p in decoded.split("/") if p]
    if ".." in raw_parts:
        return None, HTTPStatus.FORBIDDEN

    normalized = posixpath.normpath(decoded or "/")
    if normalized == "/":
        target = ui_dir / "index.html"
        root = ui_dir
    elif normalized == "/SUBMISSION.md":
        target = repo_root / "SUBMISSION.md"
        root = repo_root
    elif normalized == "/assumptions.yaml":
        target = repo_root / "assumptions.yaml"
        root = repo_root
    elif normalized == "/outputs" or normalized.startswith("/outputs/"):
        rel = normalized[len("/outputs") :].lstrip("/")
        if not rel:
            return None, HTTPStatus.NOT_FOUND
        target = output_dir / rel
        root = output_dir
    else:
        rel = normalized.lstrip("/")
        if not rel:
            target = ui_dir / "index.html"
        else:
            target = ui_dir / rel
        root = ui_dir

    try:
        resolved_root = root.resolve()
        resolved_target = target.resolve()
    except OSError:
        return None, HTTPStatus.NOT_FOUND

    if not resolved_target.is_relative_to(resolved_root):
        return None, HTTPStatus.FORBIDDEN
    if not resolved_target.is_file():
        return None, HTTPStatus.NOT_FOUND
    return resolved_target, HTTPStatus.OK


class _StaticUIHandler(BaseHTTPRequestHandler):
    """Read-only HTTP request handler for UI assets, outputs, and spec files."""

    def __init__(
        self,
        *args: Any,
        ui_dir: Path,
        output_dir: Path,
        repo_root: Path,
        **kwargs: Any,
    ) -> None:
        self._ui_dir = ui_dir
        self._output_dir = output_dir
        self._repo_root = repo_root
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Emit concise server logs via standard logging instead of stderr noise."""
        logging.debug("HTTP %s - %s", self.address_string(), format % args)

    def _serve(self, head_only: bool) -> None:
        url_path = urlsplit(self.path).path
        target, status = resolve_safe_asset_path(
            url_path=url_path,
            ui_dir=self._ui_dir,
            output_dir=self._output_dir,
            repo_root=self._repo_root,
        )
        if status != HTTPStatus.OK or target is None:
            self.send_error(status.value, status.phrase)
            return

        data = target.read_bytes()
        self.send_response(HTTPStatus.OK.value)
        self.send_header("Content-Type", _guess_content_type(target))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def do_GET(self) -> None:
        self._serve(head_only=False)

    def do_HEAD(self) -> None:
        self._serve(head_only=True)


def create_ui_server(
    host: str,
    port: int,
    output_dir: Path,
    repo_root: Path | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a configured ThreadingHTTPServer for the local UI."""
    root = (repo_root or _REPO_ROOT).resolve()
    ui_dir = root / "ui"
    out_dir = output_dir.resolve()
    handler_cls = partial(
        _StaticUIHandler,
        ui_dir=ui_dir,
        output_dir=out_dir,
        repo_root=root,
    )
    return ThreadingHTTPServer((host, port), handler_cls)


def _print_benchmark_summary(summary: dict[str, Any], output_dir: Path) -> None:
    """Print concise benchmark summary and leaderboard to stdout."""
    mode = summary.get("mode_label", "quick" if summary.get("quick_mode") else "full")
    src = summary.get("threshold_source", "assumptions.yaml")
    print(
        f"threshold={summary['calibrated_threshold']:.2f} source={src} "
        f"mode={mode} | runtime={summary['runtime_seconds']:.2f}s | output_dir={output_dir}"
    )
    for row in summary.get("overall_leaderboard", []):
        print(
            f"  #{row['rank']} {row['strategy']:20s} "
            f"core_pnl={row['core_mean_pnl']:8.2f} "
            f"sharpe={row['core_mean_sharpe']:6.2f} "
            f"tox_pnl={row['toxic_heavy_mean_pnl']:8.2f} "
            f"no_inf_pnl={row['no_informed_mean_pnl']:7.2f}"
        )


def _print_tournament_summary(payload: dict[str, Any], output_dir: Path) -> None:
    """Print concise tournament standings to stdout."""
    print(
        f"Tournament complete ({payload['n_matches']} matches) | "
        f"output_dir={output_dir}"
    )
    for row in payload.get("leaderboard", []):
        print(
            f"  #{row['rank']} {row['strategy']:20s} "
            f"pts={row['points']:3d} wins={row['wins']:2d} "
            f"mean_pnl={row['mean_pnl']:8.2f} sharpe={row['mean_sharpe']:6.2f}"
        )


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with run, bench, tournament, and ui commands."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Adversarial Market-Making Simulator, Benchmark, Tournament & UI CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run simulation pipeline and export all artifacts")
    run_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    run_p.add_argument("--config", type=Path, default=None)
    run_p.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced seed/regime subset for fast smoke verification",
    )

    bench_p = sub.add_parser("bench", help="Run full benchmark, calibration, and sensitivity")
    bench_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    bench_p.add_argument("--config", type=Path, default=None)

    tour_p = sub.add_parser("tournament", help="Run simultaneous multi-agent LOB tournament")
    tour_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    tour_p.add_argument("--config", type=Path, default=None)
    tour_p.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="Strategy keys to enter into the tournament (default: all registered)",
    )

    ui_p = sub.add_parser("ui", help="Start local stdlib HTTP server for the offline dashboard")
    ui_p.add_argument("--host", type=str, default="127.0.0.1")
    ui_p.add_argument("--port", type=int, default=8000)
    ui_p.add_argument("--output-dir", type=Path, default=Path("outputs"))

    cal_p = sub.add_parser(
        "calibrate",
        help="Calibrate toxicity_threshold on train_seeds, write calibration.json, update assumptions.yaml",
    )
    cal_p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    cal_p.add_argument("--config", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        summary = run_benchmark(
            config_path=args.config,
            output_dir=args.output_dir,
            quick=bool(args.quick),
        )
        _print_benchmark_summary(summary, args.output_dir)
        return 0

    if args.command == "bench":
        summary = run_benchmark(
            config_path=args.config,
            output_dir=args.output_dir,
            quick=False,
        )
        _print_benchmark_summary(summary, args.output_dir)
        return 0

    if args.command == "tournament":
        prev_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.ERROR)
        try:
            from src.agents.registry import list_strategies

            cfg = load_config(args.config)
            strategies = list(args.strategies) if args.strategies else list_strategies()
            payload = run_tournament(
                strategies=strategies,
                config=cfg,
                output_dir=args.output_dir,
            )
            _print_tournament_summary(payload, args.output_dir)
            return 0
        finally:
            logging.getLogger().setLevel(prev_level)

    if args.command == "ui":
        server = create_ui_server(
            host=str(args.host),
            port=int(args.port),
            output_dir=args.output_dir,
            repo_root=_REPO_ROOT,
        )
        bound_host, bound_port = server.server_address[:2]
        host_str = (
            bound_host.decode("utf-8") if isinstance(bound_host, bytes) else str(bound_host)
        )
        print(
            f"Serving market-making UI at http://{host_str}:{bound_port}/ "
            f"(outputs={args.output_dir.resolve()})"
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down UI server.")
        finally:
            server.server_close()
        return 0

    if args.command == "calibrate":
        cfg = load_config(args.config)
        splits = cfg["splits_and_evaluation"]
        train_seeds = [int(s) for s in splits["train_seeds"]]
        cal_regimes = [
            r for r in ("calm", "volatile", "toxic_heavy") if r in cfg["price_and_flow_regimes"]
        ]
        cal = calibrate_toxicity_threshold(
            config=cfg,
            train_seeds=train_seeds,
            regimes=cal_regimes,
            output_dir=args.output_dir,
        )
        updated_th = apply_calibration_to_assumptions(
            Path(args.output_dir) / "calibration.json",
            args.config,
        )
        print(
            f"Calibrated toxicity_threshold={updated_th:.2f} on {len(train_seeds)} train_seeds "
            f"-> {Path(args.output_dir) / 'calibration.json'}"
        )
        _ = cal
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
