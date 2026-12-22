FROM python:3.11-slim
RUN pip install --no-cache-dir ray==2.56.0 numpy==2.2.6
ENV RAY_USAGE_STATS_ENABLED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /lab
COPY ray-source/ray_ascend ray_ascend
COPY alarm_reserve.py evening.py evening_live.py ./
COPY observability/live.py observability/
COPY examples/load-candidate.json examples/
