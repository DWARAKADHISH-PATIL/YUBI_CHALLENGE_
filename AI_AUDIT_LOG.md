# AI Assistance Audit Log

This log documents all LLM tools used during development of `yubi-challenge-ps3`, along with real defects produced by AI-generated code, their root-cause diagnoses, and verified fixes.

## Tools & Models Used

- **Orchestrator & Engineering Assistant**: Antigravity agentic coding system powered by Google DeepMind Gemini model (lead coordinator + parallel `module-engineer` subagents for Simulator, Strategies, Risk, Metrics, Tests, Benchmarks/Tournament, Notebooks, and Reviewer).
- **Static & Runtime Verification Tooling**: `ruff==0.17.6`, `mypy==2.4.1`, `pytest==9.2.0`, `hypothesis==6.170.28`, `nbconvert==7.17.6`, `playwright-core@1.51.1` + headless Chrome, `axe-core@4.10.2`.

## Documented AI Flaws, Diagnoses & Fixes

### 1. Avellaneda-Stoikov Unit Scaling & Skew Collapse (`src/agents/avellaneda_stoikov.py`)
- **Flaw**: Initial Agent B code computed `kappa_usd = kappa / tick_size` (`1.5 / 0.01 = 150.0`), yielding `(2/gamma)*ln(1 + gamma/kappa_usd) = 0.0133 USD` (0.66 ticks half-spread, clamped to 1 tick), AND capped `max_r_shift = half_spread_ticks - min_half_spread_ticks = 0`.
- **Impact**: `AvellanedaStoikovAgent` produced zero inventory skew and quoted a constant 1-tick half-spread—behaving identically to `NaiveMidAgent` (`-87.53 USD` in `toxic_heavy`).
- **Diagnosis & Fix**: Recalibrated A-S parameters in `assumptions.yaml` (`gamma=0.14`, `kappa=0.32` per tick) so base half-spread scales naturally with tick/volatility, and updated `max_r_shift = max(1, half_spread_ticks // 2)` with a strict mid-price guard so inventory skew shifts quotes without crossing mid.

### 2. Toxicity-Aware Reservation Feedback Explosion (`src/agents/toxicity_aware.py`)
- **Flaw**: `ToxicityAwareAgent` originally (a) shifted `r_adj_usd` *toward* `flow_dir` (`+0.5 * flow_dir * ...`), chasing short-term price spikes, (b) updated OFI with symmetric fast decay (`alpha=0.25`), causing spreads to collapse mid-burst, and (c) forgot to clamp `base_half_int` to `max_half_spread_ticks` when computing `max_r_shift = base_half_int // 2`.
- **Impact**: On `volatile` and `toxic_heavy` seed `2`, high instantaneous `sigma^2` caused `max_r_shift` to explode exponentially, driving quoted asks to `4,285,864` ticks (`$42,858.64`) and book mid to `$25,252.07`.
- **Diagnosis & Fix**: Clamped `base_half_int` to `[min_half_spread_ticks, max_half_spread_ticks]`, removed flow-chasing reservation shift in favor of purely defensive asymmetric spread widening and size scaling, and introduced a fast-attack (`0.35`) / slow-decay (`0.04`) envelope on `Phi_t`.

### 3. NoiseTrader Mid-Price Decoupling (`src/sim/order_flow.py`)
- **Flaw**: `NoiseTrader.step` anchored limit orders exclusively to `book.mid_ticks()` (or `best_bid + 1` on one-sided books), ignoring `fallback_fair_ticks` whenever any resting order remained.
- **Impact**: After aggressive sweeps by `InformedTrader`, the LOB mid walked randomly to `$32.38`–`$133.13` while latent fair value remained `$99.15`–`$100.74`.
- **Diagnosis & Fix**: Anchored `NoiseTrader` limit placement to a bounded blend of causal `fair_ticks_at(t)` and `mid_ticks` (falling back strictly to `fair_ticks_at(t)` on one-sided or decoupled books).

### 4. Circular Package Import & One-Sided PnL Reconciliation Mismatch (`src/sim/engine.py`)
- **Flaw**: Importing `src.agents.registry` before `src.sim.engine` caused an `ImportError` circular import via `src.agents.base` -> `src.sim.__init__` -> `src.sim.engine`. Additionally, `_record_agent_trace` marked one-sided books against latent `fair_value` while `analytics.py` marked against `last_known_mid_price`, causing `PnL reconciliation failed` on `toxic_heavy` runs.
- **Diagnosis & Fix**: Moved `MarketMaker` import in `src/sim/engine.py` under `if TYPE_CHECKING:`, switched trace/result marking fallback to causal `last_known_mid_price`, recorded a final `"END"` trace at `episode_duration_ms`, and restored unconditional `verify_reconciliation=True`.

### 5. Trading-Desk UI Bugs Caught by Visual & Accessibility Audits (`ui/app.js`, `ui/styles.css`, `ui/index.html`)
- **Flaws**:
  1. `uPlot` defaulted X-axes to Unix epoch timestamps (`1/1/70 5:30am`) because `scales: { x: { time: false } }` was omitted.
  2. Initial `ui/app.js` referenced `episodes`/`sensitivity_sets`/`n_test_seeds` instead of the actual `traces`/`replays`/`sets`/`test_seeds` schema keys emitted by `benchmark.py`.
  3. `axe-core` flagged WCAG AA color-contrast failure (`4.34:1 < 4.5:1`) on `#15803d` green text over `#efefe9` highlighted rows, plus missing `tabindex="0"` on `.table-wrap` scrollable containers and a missing `<link rel="icon">` causing a 404 console error.
- **Diagnosis & Fix**: Added `scales: { x: { time: false } }` with `0s..60s` tick labels, aligned JSON schema lookups against `outputs/*.json`, darkened light-mode `--pos` to `#116932` (`>5.5:1`), added `tabindex="0"` to `.table-wrap`, and verified zero serious/critical `axe-core` findings across 1280px/390px and light/dark themes.

### 6. Multi-Level Sweep TRADE Event Undercounting (Found during human review)
- **Flaw**: `LimitOrderBook.submit_order` returns interleaved `[maker, taker, maker, taker, ...]` fills, and `SimulationEngine._maybe_emit_market_update` and `_broadcast_market_data` used `fills[-1]` to populate `last_trade_size` and `last_trade_price_ticks`, dropping earlier executions in multi-level sweeps; `_execute_exogenous_actions` also emitted once per batch instead of once per order.
- **Impact**: `ToxicityAwareAgent._update_vpin` undercounted traded volume on sweeps and could see mixed aggressor sides across batched exogenous actions.
- **Diagnosis & Fix**: Fixed in commit `ef87b30`: added `fill_ledger` to `LimitOrderBook`, parameterized `matching_and_fees.trade_event_granularity: per_taker_fill` in `assumptions.yaml`, updated `_execute_exogenous_actions` to emit per incoming order, and updated `_maybe_emit_market_update` / `_broadcast_market_data` to emit one `TRADE` `MarketDataEvent` per taker fill (`is_maker == False`) in fill order while preserving single-delivery `on_fill` semantics. Added `test_trade_events_conserve_taker_volume`.

### 7. Initial Mark Price Initialized from Latent Fair Value (Found During Human Review)
- **Flaw**: `_EpisodeState.__init__` initialized `last_known_mid_price` via `fair_process.fair_value_at(0)`, reading latent fair value into an observable state variable.
- **Diagnosis & Fix**: Initialized `last_known_mid_price` from the public opening price `init_price_ticks * tick_size`, isolated diagnostic fair-value reads behind `_analysis_fair_value(..., analysis=True)`, and added `test_initial_mark_price_never_reads_fair_value`.

### 8. Lookahead Test Cutoff Coverage Gap (Found During Human Review)
- **Flaw**: `test_strict_no_lookahead_perturbation` only perturbed fair value beyond `t0 + informed_horizon + step`, leaving `(t0, t0 + horizon]` untested for non-informed regimes.
- **Diagnosis & Fix**: Kept the original test intact and added `test_agent_decisions_invariant_to_future_fair_value_in_no_informed_regime` perturbing `FairValueProcess._grid` from `t0_ms + 1` onwards in `no_informed` and verifying identical `on_market_data`, `on_fill`, and `on_timer` decisions `<= t0_ms`.

### 9. Silent Drops on Halted / Killed Arrival in `_handle_agent_action` (Found During Human Review)
- **Flaw**: `SimulationEngine._handle_agent_action` silently returned when a delayed `PlaceOrder` arrived while `state.halted` or `agent_id in state.killed_agents`.
- **Diagnosis & Fix**: Added `RiskManager.record_arrival_rejection(...)` and recorded `RiskViolation` entries with `rule="MARKET_HALTED"` or `rule="KILL_SWITCH_ARRIVAL"` (`action_taken="REJECTED"`) before dropping the order. Added `test_halted_and_killed_arrival_drops_record_risk_violations`.

### 10. Order-Sensitive Batch Cancel vs. Place Rejection (`src/risk/risk_manager.py`) (Found During Human Review)
- **Flaw**: `RiskManager.filter_actions` evaluated `actions` in raw list order, rejecting a `PlaceOrder` listed before a `CancelOrder` in the same batch that would have removed the conflicting resting order.
- **Diagnosis & Fix**: Partitioned `actions` into cancels (`CancelOrder`, `CancelAll`) followed by `PlaceOrder`s (preserving relative placement order) after the kill-switch check, and added `test_place_before_cancel_in_same_batch_accepted`.

### 11. Runtime vs. Dev Dependency Split & Pin Verification (Found During Human Review)
- **Flaw**: `requirements.txt` bundled all 71 dev, test, and notebook packages (`ruff`, `mypy`, `pytest`, `hypothesis`, `jupyter`/`nbconvert`, `debugpy`) into the production Docker image, and `data/` lacked `.gitkeep`.
- **Diagnosis & Fix**: Verified all 71 exact `==` pins resolve via `pip install --dry-run` in a clean Python 3.14 virtualenv, split `requirements.txt` (runtime: `numpy==2.5.5`, `pyyaml==6.0.4`) from `requirements-dev.txt` (all dev/test/notebook exact pins), updated `Makefile` `test` target to install `requirements-dev.txt`, added `data/.gitkeep`, and documented in `CHANGELOG.md`.

### 12. Explicit Toxicity Threshold Calibration Provenance (Found During Human Review)
- **Flaw**: `calibrate_toxicity_threshold` returned calibration diagnostics in memory without persisting `outputs/calibration.json`, and lacked an explicit `make calibrate` target linking `outputs/calibration.json` to `assumptions.yaml`.
- **Diagnosis & Fix**: Updated `calibrate_toxicity_threshold` to persist `outputs/calibration.json` (including `best_threshold`, `train_seeds`, and `candidate_thresholds`), added `apply_calibration_to_assumptions`, added `python -m src.cli calibrate` and `make calibrate`, and added `test_calibration_writes_json_and_excludes_test_seeds` asserting no test seed (`1000..1024`) appears in calibration seeds.

### 13. `run --quick` Recalibration Drift & Diagnostic Threshold Naming (Found During Human Review)
- **Flaw**: `run --quick` re-ran `calibrate_toxicity_threshold` on a reduced grid `[0.32..0.55]` without `0.25`, selecting `0.32` and overwriting `outputs/calibration.json`; additionally `compute_toxicity_calibration` named its 75th-percentile move cutoff `"threshold"`.
- **Diagnosis & Fix**: Updated `run_benchmark` (`run` and `bench`) to read `toxicity_threshold` strictly from `assumptions.yaml` without recalibrating or writing `calibration.json` (only `src.cli calibrate` / `make calibrate` calibrates and updates `assumptions.yaml`), kept `--quick` on the same threshold and grid with fewer seeds, printed `threshold=0.25 source=assumptions.yaml` on the first output line, renamed `diagnostic_bin_threshold` in `analytics.py`, and added `test_run_does_not_change_threshold`.

### 14. Container Output Parity & `make verify` Determinism Gate (Found During Human Review)
- **Flaw**: `Dockerfile` CMD ran `run --quick` without verifying deterministic parity against committed benchmark results.
- **Diagnosis & Fix**: Tracked `outputs/summary.json`, `outputs/tournament.json`, and `outputs/calibration.json` in git, added `src.cli verify` and `make verify` (running `bench` into a temp directory and comparing every deterministic key in `summary.json` and `tournament.json` within `1e-9`), and updated `Dockerfile` CMD to `make run && make verify REF_DIR=/app/.reference && make ui`.

### 15. Review of `d7d88813` (`_execute_tasks` Process-Pool Threshold in `src/tournament/benchmark.py`)
- **Change Reviewed**: Commit `d7d88813` raised the sequential threshold in `_execute_tasks` from `len(tasks) < 8` to `len(tasks) <= 45` to avoid `ProcessPoolExecutor` spawn overhead on small batches (e.g., 25-seed single-regime/strategy batches).
- **Correctness & Determinism Proof**: Each episode worker `_run_episode_worker(task)` is purely functional and seeds its RNG solely from the task's deterministic `(seed, regime, strategy, config)`. Re-running `python -m src.cli bench` in a detached worktree with `len(tasks) < 8` vs. `len(tasks) <= 45` produced identical deterministic leaderboard and strategy metrics (`core_pnl=40.21, -2.65, -26.66, -28.04, -77.94`; `tox_pnl=29.00, -17.50, -56.31, -49.63, -126.83`), while cutting full-benchmark wall-clock runtime on Windows from `207.04s` to `48.93s`.

### 16. Honest Calibration Quality Disclosure (`SUBMISSION.md`, `outputs/calibration.json`) (Found During Human Review)
- **Flaw**: `SUBMISSION.md` highlighted `ToxicityAwareAgent` PnL generalization without disclosing that raw $\Phi_t$ has weak standalone probability calibration (`pearson_r=0.044`, `ece=0.297`, `brier_score=0.282` in `outputs/calibration.json`).
- **Diagnosis & Fix**: Added an explicit disclosure in `SUBMISSION.md` Section 7 citing `outputs/calibration.json` (`pearson_r=0.044`, `ece=0.297`, `brier_score=0.282`) and clarifying that $\Phi_t$ serves as an ordinal defensive trigger rather than a calibrated jump probability.

### 17. Single-Source-of-Truth Sync for `SUBMISSION.md` & `README.md` (Found During Human Review)
- **Flaw**: `SUBMISSION.md` cited stale pre-fix numbers (`296.51s` runtime, `0.314`/`0.508` fill rates) and described `make run` as calibrating; `README.md` needed the `assumptions.yaml` threshold (`0.25`) and `make verify` / 63-test updates.
- **Diagnosis & Fix**: Synced `SUBMISSION.md` Sections 2, 6, 7 and provenance keys against `outputs/{summary,sensitivity,tournament,calibration}.json` (`48.93s`, `0.309`/`0.511`, `26.67`/`29.00`), tightened `SUBMISSION.md` under 800 words, and updated `README.md`.
