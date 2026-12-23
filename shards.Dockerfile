FROM python:3.11-slim
RUN pip install --no-cache-dir numpy==2.2.6 && pip install --no-cache-dir "torch==2.7.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
WORKDIR /lab
ENV RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY ray-source/ci/cpu_sequence.py ray-source/ci/cpu_harness.py assistant_drill.py tenant_drill.py lease_ledger.py lease_worker.py shards.py shard_trial.py ./
COPY route_training.py route_review.py path_review.py path_replay.py domain_ops.py ./
COPY observability/paths.py ./observability/
COPY examples/pathtrace-51275937813.json ./examples/
COPY cpu_repeat.py ./
