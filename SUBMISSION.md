Submission Header: Problem 3, Adversarial Market-Making Agent
Candidate Name: Dwarakadhish Patil
Institution & Roll Identifier: VIT Vellore | 23BCE0201
GitHub Repository Link: https://github.com/DWARAKADHISH-PATIL/YUBI_CHALLENGE_
Target Commit Hash: ad6a82d8b552e3edee1df6636b2df26ac3759180

## 1. Problem Definition
Market makers supply continuous two-sided liquidity, earning bid-ask spread while bearing inventory risk and adverse selection from informed order flow. Against latency-advantaged snipers observing short-horizon fair-value moves, symmetric tight quoting suffers systematic post-fill losses (negative markouts). The objective is an event-driven, strictly causal quoting agent that captures spread in calm markets while bounding inventory, enforcing hard safety invariants, and defending against toxic flow.

## 2. Solution Approach
We build an offline event-driven simulation and quoting stack configured entirely in `assumptions.yaml`:
1. `make run` (`python -m src.cli run --quick`) executes the causal simulator, calibrates `ToxicityAwareAgent` on `train_seeds` (`0..19`), evaluates `test_seeds` (`1000..1024`), and exports `outputs/`.
2. `make bench` runs 25 held-out seeds across four regimes (`calm`, `volatile`, `toxic_heavy`, `no_informed`), four sensitivity sets, and a 30-match shared-LOB tournament (`296.51s`).
3. Trade-off: `ToxicityAwareAgent` sacrifices fill rate (`0.314` vs. `0.508` for `naive_mid` in `toxic_heavy`) by widening spreads and shrinking quote sizes when VPIN+OFI spikes, trading volume for positive adverse-selection-adjusted PnL.

## 3. User Interface Design
`make ui` serves an offline vanilla HTML/CSS/JS instrument panel (`ui/`, `app.js` 39.7 KB, vendored `uPlot@1.6.31` and IBM Plex fonts, zero CDNs). Eight views cover held-out Overview tables (`docs/ui/overview-1280.png`, `overview-dark-1280.png`, `overview-390.png`), Run Inspector PnL/inventory/spread plots with fill and risk markers (`inspector-1280.png`), keyboard-stepped Order Book Replay (`replay-1280.png`), Markout CI bands (`markouts-1280.png`), Toxicity Calibration (`calibration-1280.png`), Sensitivity matrix, Tournament leaderboard (`tournament-1280.png`), and Assumptions provenance. Headless Chrome checks at `1280px`/`390px` passed with zero external requests and zero serious/critical `axe-core` findings.

## 4. System Architecture & Technical Approach
`LimitOrderBook` maintains integer `price_ticks` and FIFO `deque` queues per level (`O(1)` best-quote lookup, cancel-newest self-trade prevention). Latent fair value follows a private OU jump-diffusion (`FairValueProcess`); `NoiseTrader` anchors around causal fair value plus book mid while `InformedTrader` snipes stale BBO `2000ms` ahead. `AvellanedaStoikovAgent` computes reservation price $r = s - q\gamma\sigma^2\tau$ and spread $\delta = \gamma\sigma^2\tau + \frac{2}{\gamma}\ln(1+\gamma/\kappa)$ using causal EWMA $\hat{\sigma}$ and bounded skew. `ToxicityAwareAgent` tracks VPIN (`30`-share buckets, `12`-bucket window) and EWMA top-of-book OFI under a fast-attack/slow-decay envelope $\Phi_t \in [0,1]$; above train-calibrated $\theta^*=0.25$, it widens spreads up to $3\times$, scales size down to $0.2\times$, and adds directional asymmetry.

## 5. Invariants, Concurrency & Edge Conditions
`RiskManager` enforces: (1) `bid < ask`, no self-trades (`QUOTES_CROSS_SELF_TRADE`); (2) pre-trade placement is capped within `max_inventory` (`100`), post-trade inventory can transiently exceed `100` under async latency and triggers the kill switch at `kill_switch_inventory` (`105`), and tests assert `100` in `calm` and `no_informed` while checking `volatile` and `toxic_heavy` against the kill-switch bound only; (3) size `[1, 20]`; (4) rate limit (`60`/`1000ms`); (5) kill switch (`-250 USD` or `|inv| > 105`). Violations log `WARNING` and emit `RiskViolation`; `reconcile_pnl` verifies exact fill-to-trace equality. `tests/` covers unit, invariant, no-lookahead, edge-case (empty book, zero-vol, halts, duplicate timestamps), UI, and Hypothesis LOB tests.

## 6. Empirical Benchmarks
Held-out `test_seeds` (`1000..1024`, $n=25$, `tick=$0.01`, `max_inv=100`, `5ms` order/`4ms` cancel lognormal latency, zero fees), mean PnL USD [95% bootstrap CI] and mean Sharpe:

| Strategy | `calm` PnL (Sharpe) | `volatile` PnL (Sharpe) | `toxic_heavy` PnL (Sharpe) | `no_informed` Control |
|---|---|---|---|---|
| `naive_mid` | -6.26 [-10.78,-2.14] (-0.33) | -100.74 [-117.07,-84.27] (-1.47) | -126.83 [-141.73,-112.55] (-2.03) | -5.64 [-13.39,2.30] (-0.19) |
| `fixed_spread` | 5.01 [2.31,7.61] (0.57) | -28.69 [-42.75,-13.83] (-0.46) | -56.31 [-70.85,-43.76] (-0.97) | 13.24 [8.85,17.72] (0.71) |
| `inventory_skew` | 2.31 [1.45,3.15] (0.79) | -36.79 [-45.48,-29.09] (-1.45) | -49.63 [-57.54,-42.60] (-1.27) | 2.83 [1.51,4.01] (0.48) |
| `avellaneda_stoikov` | 2.51 [1.72,3.38] (0.80) | 7.05 [0.26,13.92] (0.35) | -17.50 [-23.19,-11.98] (-0.52) | 7.59 [5.82,9.35] (1.29) |
| `toxicity_aware` | 11.02 [8.65,13.42] (1.61) | 80.61 [73.68,87.30] (2.59) | 29.00 [24.74,32.78] (1.52) | 27.60 [23.60,32.25] (1.96) |

In `toxic_heavy`, `toxicity_aware` stays positive across sensitivity sets (`high_latency` `24.24`, `maker_rebate_taker_fee` `32.10`, `tight_risk_wide_tick` `45.72`, `deep_informed_horizon` `36.15`) and wins the 30-match shared-LOB tournament (`77` pts, `22` wins, mean PnL `-1.97` USD—negative when 5 MMs split uninformed flow—ahead of `avellaneda_stoikov` `45` pts, `-21.51` USD).

## 7. Trade-off Analysis & Scalability Limits
Train-calibrated $\theta^*=0.25$ generalizes cleanly (`26.67` train vs. `29.00` held-out PnL in `toxic_heavy`), while `naive_mid` fails under informed sniping (`-126.83`) and loses `-5.64` in `no_informed` due to noise-flow queue risk. However, as a standalone point-in-time probability predictor, raw $\Phi_t$ is weakly calibrated (`outputs/calibration.json`: `pearson_r=0.044`, `ece=0.297`, `brier_score=0.282`), acting effectively as an ordinal defensive regime trigger rather than a well-calibrated probability of a 1000ms price jump. At 10x message rate, Python `heapq` event dispatch, per-event `top_levels` re-aggregation, and `O(N)` trace recording become bottlenecks. Remediation: incremental dirty-level BBO cache, Cython/Rust LOB core, and ring-buffered telemetry.

## 8. AI Assistance Audit Log
Built with Antigravity (Google DeepMind Gemini coordinator/subagents) plus `ruff==0.17.6`, `mypy==2.4.1`, `pytest==9.2.0`, `hypothesis==6.170.28`, and `axe-core@4.10.2`. Real AI flaw fixed: `ToxicityAwareAgent` left `base_half_int` unclamped inside `max_r_shift`, causing exponential feedback to `$42,858.64` on `seed=2`; clamping to `max_half_spread_ticks` and removing flow-chasing shifts resolved it. Also fixed `uPlot` epoch X-axis, WCAG contrast (`4.34:1` -> `>5.5:1`), and multi-level sweep `TRADE` emission. See [AI_AUDIT_LOG.md](AI_AUDIT_LOG.md).

<!-- Provenance: outputs/summary.json(calibrated_threshold,runtime_seconds,aggregates.<regime>.<strategy>.total_pnl|sharpe_ratio,train_vs_test_generalization.toxicity_aware.toxic_heavy); outputs/sensitivity.json(sets.<set>.regimes.toxic_heavy.toxicity_aware.total_pnl.mean); outputs/tournament.json(leaderboard[*].rank|points|wins|mean_pnl); outputs/calibration.json(best_threshold) -->
