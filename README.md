# Yubi Engineering Campus Challenge — PS3: Adversarial Market-Making Agent

An event-driven market-making simulator, risk-bounded quoting engine, quantitative benchmark suite, and offline trading-desk inspector built for **Problem Statement 3: Adversarial Market-Making Agent**.

## Architecture & Execution Flow

```
assumptions.yaml ──▶ src/sim/ (LimitOrderBook + FairValueProcess + NoiseTrader + InformedTrader)
                          │  strictly causal MarketDataEvent / FillEvent / TimerEvent
                          ▼
                    src/agents/ (NaiveMid, FixedSpread, InventorySkew, AvellanedaStoikov, ToxicityAware)
                          │  OrderAction (PlaceOrder, CancelOrder, CancelAll)
                          ▼
                    src/risk/ (RiskManager: quote cross, inventory cap, size clip, rate limit, kill switch)
                          │  approved causal actions + sampled lognormal latency
                          ▼
                    src/metrics/ & src/tournament/ ──▶ outputs/*.json, *.csv ──▶ ui/ & notebooks/
```

- **Strict Causality & No Lookahead**: `MarketDataEvent` exposes only observable top-5 book levels and trades at `timestamp_ms`. `FairValueProcess` is private to the simulator (`InformedTrader` queries `t + k` ms inside the engine; `MarketMaker` agents never observe fair value or future timestamps).
- **Exact Tick Accounting**: All LOB prices use integer `price_ticks` and FIFO `deque` queues per level, preventing float drift in PnL reconciliation.
- **Train/Test Discipline**: `ToxicityAwareAgent`'s VPIN+OFI threshold (`toxicity_threshold: 0.25` in `assumptions.yaml`) is calibrated strictly on `train_seeds` (`0..19`) via `make calibrate` (writing `outputs/calibration.json` and updating `assumptions.yaml`) and read directly by `make run` / `make bench` on disjoint `test_seeds` (`1000..1024`), alongside a `no_informed` control and four `assumptions.yaml` sensitivity sets.

## One-Command Execution

### Local (`make` or Python)
```bash
# Quick end-to-end run (< 15s) generating outputs/
make run

# Full held-out benchmark (25 test seeds x 4 regimes + 4 sensitivity sets + 30-match tournament, ~49s)
make bench

# Verify deterministic parity against committed outputs/*.json (tol 1e-9)
make verify

# Automated unit, invariant, edge-case, and Hypothesis property tests (63 tests)
make test

# Execute reproducible analysis notebook top-to-bottom -> outputs/analysis.html
make notebook

# Launch offline static trading-desk UI on http://127.0.0.1:8000
make ui
```

On Windows without `make`, invoke via `.venv\Scripts\python.exe -m src.cli <run|bench|tournament|ui>` or `.\.venv\Scripts\python.exe -m pytest`.

### Docker
```bash
docker build -t yubi-ps3 .
docker run --rm -p 8000:8000 yubi-ps3
```
The container runs `make run && make verify REF_DIR=/app/.reference && make ui` and serves the offline UI at `http://localhost:8000` within 3 minutes.

## Repository Layout

- `assumptions.yaml` — Every market-structure, latency, fee, regime, risk, split, and sensitivity parameter with units and rationale.
- `src/sim/` — `LimitOrderBook`, `FairValueProcess`, `NoiseTrader`, `InformedTrader`, and `SimulationEngine`.
- `src/agents/` — `MarketMaker` ABC and 5 strategies (`naive_mid`, `fixed_spread`, `inventory_skew`, `avellaneda_stoikov`, `toxicity_aware`).
- `src/risk/` — Pre-trade & runtime `RiskManager` + `reconcile_pnl`.
- `src/metrics/` — `EpisodeMetrics`, markouts, adverse-selection cost, bootstrap CIs, and toxicity calibration.
- `src/tournament/` — Multi-agent shared-LOB tournament runner and benchmark pipeline.
- `tests/` — 63 unit, invariant, edge-case, UI static, and Hypothesis property-based tests.
- `notebooks/analysis.ipynb` — Reproducible analysis notebook reading from `outputs/`.
- `ui/` — Self-contained offline desk UI (`uPlot@1.6.31`, vendored IBM Plex fonts, zero CDNs).
- `docs/ui/` — Headless Chrome screenshots at `1280px` and `390px` (light and dark themes).
