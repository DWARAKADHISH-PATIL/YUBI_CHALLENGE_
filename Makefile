PYTHON ?= python
OUTPUT_DIR ?= outputs
REF_DIR ?= outputs
HOST ?= 0.0.0.0
PORT ?= 8000

.PHONY: run test bench calibrate verify notebook ui lint clean

run:
	$(PYTHON) -m src.cli run --output-dir $(OUTPUT_DIR) --quick

bench:
	$(PYTHON) -m src.cli bench --output-dir $(OUTPUT_DIR)

calibrate:
	$(PYTHON) -m src.cli calibrate --output-dir $(OUTPUT_DIR)

verify:
	$(PYTHON) -m src.cli verify --reference-dir $(REF_DIR)

tournament:
	$(PYTHON) -m src.cli tournament --output-dir $(OUTPUT_DIR)

test:
	$(PYTHON) -m pip install -q -r requirements-dev.txt
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src tests

notebook:
	$(PYTHON) -m jupyter nbconvert --to html --execute notebooks/analysis.ipynb --output-dir $(OUTPUT_DIR) --ExecutePreprocessor.timeout=120 --ExecutePreprocessor.kernel_name=python3

ui:
	$(PYTHON) -m src.cli ui --host $(HOST) --port $(PORT) --output-dir $(OUTPUT_DIR)

clean:
	rm -rf $(OUTPUT_DIR) .pytest_cache .mypy_cache .ruff_cache
