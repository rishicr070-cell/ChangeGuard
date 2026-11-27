# Build the installable application, then copy only its runtime environment.
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements-runtime.lock .
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --require-hashes -r requirements-runtime.lock
COPY README.md setup.py pyproject.toml ./
COPY changeguard/ ./changeguard/
COPY app/ ./app/
RUN pip install --no-cache-dir --no-deps .

FROM python:3.12-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    CHANGEGUARD_DATA_DIR=/var/lib/changeguard/data \
    CHANGEGUARD_MODELS_DIR=/var/lib/changeguard/models \
    CHANGEGUARD_REPORTS_DIR=/var/lib/changeguard/reports
RUN useradd --create-home --uid 1000 changeguard \
    && mkdir -p /var/lib/changeguard/data /var/lib/changeguard/models /var/lib/changeguard/reports \
    && chown -R changeguard:changeguard /var/lib/changeguard
USER changeguard
WORKDIR /var/lib/changeguard
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/health', timeout=2)"]
ENTRYPOINT ["python"]
CMD ["-m", "app.main", "--host", "0.0.0.0", "--port", "8501"]
