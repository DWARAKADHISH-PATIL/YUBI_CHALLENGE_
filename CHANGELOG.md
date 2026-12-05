# Changelog

## [fix/review-round-1] - 2026-12-04
- Verified all 71 exact `==` dependency pins via `pip install --dry-run` in a clean Python 3.14 virtualenv (`numpy==2.5.5`, `pyyaml==6.0.4`, `pandas==3.1.2`, `python-dateutil==4.0.0`, `pytest==9.2.0`, `mypy==2.4.1`, `ruff==0.17.6` all resolved cleanly).
- Split `requirements.txt` (runtime only: `numpy==2.5.5`, `pyyaml==6.0.4`) from `requirements-dev.txt` (test, lint, typecheck, and Jupyter notebook tooling), keeping `Dockerfile` slim with runtime-only pins and updating `Makefile` `test` target to install `requirements-dev.txt`.
- Added `data/.gitkeep` so `Dockerfile` `COPY data ./data` never fails on an empty `data/` directory.
