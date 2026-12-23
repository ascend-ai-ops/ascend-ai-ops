FROM python:3.11-slim
RUN pip install --no-cache-dir ray==2.56.0 numpy==2.2.6 && pip install --no-cache-dir "torch==2.7.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
WORKDIR /lab
ENV RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY ray-source/ci/cpu_sequence.py ray-source/ci/cpu_harness.py assistant_drill.py tenant_drill.py lease_ledger.py lease_worker.py reclaim_live.py reclaim_review.py pool_live.py pool_review.py lease_review.py lease_bill.py confluence_live.py shared_link.py burst_link.py link_held.py margin_held.py service_budget.py domain_ops.py alarm_reserve.py evening.py ./
COPY observability/live.py observability/path_live.py observability/paths.py observability/paths.json observability/
COPY examples/load-candidate.json examples/
