# Pinned Python 3.14.0-slim-bookworm digest for deterministic offline execution
FROM python:3.14.0-slim-bookworm@sha256:d13fa0424035d290decef3d575cea23d1b7d5952cdf429df8f5542c71e961576

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install make for one-command `make run` / `make test` / `make bench` inside Docker
RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY assumptions.yaml Makefile pyproject.toml README.md SUBMISSION.md AI_AUDIT_LOG.md CHANGELOG.md ./
COPY src ./src
COPY tests ./tests
COPY notebooks ./notebooks
COPY data ./data
COPY ui ./ui
COPY outputs/summary.json outputs/tournament.json outputs/calibration.json ./outputs/
COPY outputs/summary.json outputs/tournament.json outputs/calibration.json /app/.reference/

EXPOSE 8000

CMD ["sh", "-c", "make run && make verify REF_DIR=/app/.reference && make ui"]
