FROM ghcr.io/astral-sh/uv:0.10.3 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/satlab POLARS_MAX_THREADS=2 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --only-group recorder
COPY src ./src
USER 65532:65532
ENTRYPOINT ["/opt/satlab/bin/python", "-m", "satlab.cloud_worker"]
CMD ["worker"]
