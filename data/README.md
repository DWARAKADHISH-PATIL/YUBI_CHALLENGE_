# Data Policy & Sample Market Data

Primary data source: **Synthetic Seeded Event-Driven Simulator** (`src/sim/`).

- All training (`train_seeds: 0..19`) and held-out evaluation (`test_seeds: 1000..1024`) episodes are deterministically generated offline from `assumptions.yaml`.
- No network access or external proprietary dataset is required for `make run`, `make bench`, `make test`, `make notebook`, or `make ui`.
- `sample_seed_1000_calm_episodes.json` (if exported) or `outputs/` holds small reproducible snapshots generated directly by `src.cli`.
