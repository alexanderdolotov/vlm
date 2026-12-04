# Code and libraries only; data, models and results are on the shared volume. From the repository root:
#   docker build --platform linux/amd64 -f k8s/Dockerfile -t <registry>/cardd-ray:0.1 .
FROM rayproject/ray:2.60.1-py313-gpu

COPY requirements-ray.txt /tmp/requirements-ray.txt
RUN pip install --no-cache-dir -r /tmp/requirements-ray.txt

COPY --chown=ray:users *.py /app/
COPY --chown=ray:users k8s/pipeline.sh /app/pipeline.sh
WORKDIR /app
ENV PYTHONPATH=/app MLFLOW_DISABLE_TELEMETRY=true RAY_USAGE_STATS_ENABLED=0 HF_HUB_DISABLE_TELEMETRY=1
