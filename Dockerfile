# syntax=docker/dockerfile:1.7

FROM python:3.12.6-slim-bookworm@sha256:ad48727987b259854d52241fac3bc633574364867b8e20aec305e6e7f4028b26 AS builder
WORKDIR /build
COPY requirements.lock .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --require-hashes --only-binary=:all: --no-deps -r requirements.lock

FROM python:3.12.6-slim-bookworm@sha256:ad48727987b259854d52241fac3bc633574364867b8e20aec305e6e7f4028b26 AS runtime-base
RUN useradd --create-home --uid 10001 aegis
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/opt/numba_cache
WORKDIR /app
COPY --chown=aegis:aegis configs ./configs
COPY --chown=aegis:aegis src ./src
COPY --chown=aegis:aegis README.md SUBMISSION.md ./
RUN mkdir -p /opt/numba_cache /app/artifacts && chown -R aegis:aegis /app /opt/numba_cache /app/artifacts
USER aegis
RUN python -c "import numpy, numba, pydantic, yaml, typer, structlog, orjson, aegis" \
    && python -m aegis.cli warmup

FROM runtime-base AS test
USER root
COPY configs/locks/requirements-dev.lock /tmp/requirements-dev.lock
RUN /opt/venv/bin/pip install --no-cache-dir --retries 5 --default-timeout 120 --require-hashes --only-binary=:all: --no-deps -r /tmp/requirements-dev.lock
COPY --chown=aegis:aegis pyproject.toml uv.lock requirements.lock Makefile .gitattributes .gitignore .dockerignore Dockerfile ./
COPY --chown=aegis:aegis tests ./tests
COPY --chown=aegis:aegis docs ./docs
COPY --chown=aegis:aegis artifacts/full ./artifacts/full
COPY --chown=aegis:aegis dashboard ./dashboard
USER aegis
RUN python -c "import pytest, hypothesis, ruff, mypy, coverage, scipy, sklearn"
CMD ["python", "-m", "pytest", "-q"]

FROM runtime-base AS runtime
USER aegis
RUN python -c "import numpy, numba, pydantic, yaml, typer, structlog, orjson, aegis"
CMD ["python", "-m", "aegis.cli", "run", "--config", "configs/quick.yaml"]
