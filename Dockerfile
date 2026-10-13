FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PRAJAPATT_API_HOST=0.0.0.0 \
    PRAJAPATT_MEMORY_DB=/var/data/memory.sqlite3

WORKDIR /app

COPY requirements-gateway.txt ./
RUN apt-get update \
    && apt-get install --no-install-recommends -y gosu \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-gateway.txt \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app app \
    && mkdir -p /var/data \
    && chown app:app /var/data

COPY --chown=app:app api ./api
COPY --chown=app:app src ./src
COPY --chmod=755 docker-entrypoint.sh /usr/local/bin/docker-entrypoint

ENTRYPOINT ["/usr/local/bin/docker-entrypoint"]

EXPOSE 8000

CMD ["python", "-m", "api"]
