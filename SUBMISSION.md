Submission Header: Problem 3, Adversarial Market-Making Agent
Candidate Name: Dwarakadhish Patil
Institution & Roll Identifier: VIT Vellore | 23BCE0201
GitHub Repository Link: https://github.com/DWARAKADHISH-PATIL/YUBI_CHALLENGE_
Target Commit Hash: d7d88813e7e75e7c755e1623ffd41389f93a7f7d

## 1. Problem Definition
Market makers supply continuous two-sided liquidity, earning bid-ask spread while bearing inventory risk and adverse selection from informed order flow. Against latency-advantaged snipers observing short-horizon fair-value moves, symmetric tight quoting suffers systematic post-fill losses (negative markouts). The objective is an event-driven, strictly causal quoting agent that captures spread in calm markets while bounding inventory, enforcing hard safety invariants, and defending against toxic flow.

## 2. Solution Approach
We build an offline event-driven simulation and quoting stack configured entirely in `assumptions.yaml`:
1. `make run` (`python -m src.cli run --quick`) executes the causal simulator, calibrates `ToxicityAwareAgent` on `train_seeds` (`0..19`), evaluates `test_seeds` (`1000..1024`), and exports `outputs/`.
2. `make bench` runs all 25 held-out seeds across four regimes (`calm`, `volatile`, `toxic_heavy`, `no_informed`), four sensitivity sets, and a 30-match shared-LOB tournament (`73.28s`).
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
| `naive_mid` | -6.42 [-10.99,-2.28] (-0.34) | -94.80 [-110.50,-79.87] (-1.42) | -124.30 [-139.45,-109.19] (-1.97) | -7.18 [-14.35,0.21] (-0.24) |
| `fixed_spread` | 4.82 [2.16,7.37] (0.54) | -26.09 [-38.51,-13.90] (-0.43) | -39.55 [-57.91,-20.27] (-0.73) | 13.33 [8.75,18.11] (0.71) |
| `inventory_skew` | 2.31 [1.45,3.15] (0.79) | -33.17 [-41.62,-25.58] (-1.31) | -47.63 [-56.43,-39.35] (-1.23) | 3.06 [1.71,4.29] (0.54) |
| `avellaneda_stoikov` | 2.38 [1.38,3.37] (0.78) | 8.30 [1.69,14.79] (0.42) | -15.17 [-21.86,-8.88] (-0.40) | 7.37 [5.08,10.21] (1.06) |
| `toxicity_aware` | 10.23 [8.39,12.12] (1.81) | 76.46 [70.17,82.78] (2.59) | 22.75 [19.13,26.70] (1.25) | 24.48 [20.13,29.70] (1.97) |

In `toxic_heavy`, `toxicity_aware` stays positive across all sensitivity sets (`high_latency` `23.88`, `maker_rebate_taker_fee` `26.13`, `tight_risk_wide_tick` `39.52`, `deep_informed_horizon` `32.55`) and wins the 30-match shared-LOB tournament (`76` pts, `20` wins, mean PnL `-2.91` USD—negative when 5 MMs split uninformed flow—ahead of `avellaneda_stoikov` `36` pts, `-22.77` USD).

## 7. Trade-off Analysis & Scalability Limits
Train-calibrated $\theta^*=0.25$ generalizes cleanly (`27.10` train vs. `22.75` held-out PnL in `toxic_heavy`), while `naive_mid` fails catastrophically under informed sniping (`-124.30`) and even loses `-7.18` in `no_informed` due to noise-flow queue risk. At 10x message rate, Python `heapq` event dispatch, per-event `top_levels` deepcopy/re-aggregation, and `O(N)` trace recording become bottlenecks. Remediation: incremental dirty-level BBO cache, Cython/Rust LOB core, and ring-buffered telemetry.

## 8. AI Assistance Audit Log
Built with Antigravity (Google DeepMind Gemini coordinator and subagents) plus `ruff==0.17.6`, `mypy==2.4.1`, `pytest==9.2.0`, `hypothesis==6.170.28`, and `axe-core@4.10.2`. Real AI flaw fixed: `ToxicityAwareAgent` initially left `base_half_int` unclamped inside `max_r_shift`, causing exponential reservation-price feedback to `$42,858.64` on `seed=2`; clamping to `max_half_spread_ticks` and removing flow-chasing shifts resolved it. Also fixed `uPlot` Unix-epoch X-axis formatting and WCAG contrast (`4.34:1` -> `>5.5:1`). See [AI_AUDIT_LOG.md](AI_AUDIT_LOG.md).
