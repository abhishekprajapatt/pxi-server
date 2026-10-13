FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PRAJAPATT_HOSTED_TRAINING=1

WORKDIR /workspace/server

COPY training/requirements-hosted.txt ./training/requirements-hosted.txt
COPY requirements-gateway.txt ./requirements-gateway.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r training/requirements-hosted.txt

COPY config.py ./config.py
COPY app/src ./app/src
COPY model_store.py ./model_store.py
COPY training ./training
RUN mkdir -p /workspace/server/training/models

ENTRYPOINT ["python", "-m", "training.train"]
