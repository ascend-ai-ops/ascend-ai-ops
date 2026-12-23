FROM python:3.11-slim
ARG RECOVERY_ONLY=0
RUN if [ "$RECOVERY_ONLY" = 1 ]; then pip install --no-cache-dir numpy==2.2.6; else pip install --no-cache-dir ray==2.56.0 numpy==2.2.6; fi && pip install --no-cache-dir "torch==2.7.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
WORKDIR /lab
ENV RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY ray-source/ci/cpu_sequence.py ray-source/ci/cpu_harness.py assistant_drill.py tenant_drill.py lease_ledger.py lease_worker.py lease_review.py lease_bill.py publication_bill.py path_replay.py path_review.py domain_ops.py storage_grants.py file_gate.py file_trial.py file_live.py ./
COPY observability/paths.py observability/
COPY examples/pathtrace-51275937813.json examples/
COPY restart_controller.py restart_trial.py meter_service.py meter_outbox.py meter_volume.py meter_node.py ./
COPY fork_journal.py fork_node.py ./
COPY site_guard.py site_path.py delivery_book.py checkpoint_client.py ./
COPY journey_node.py journey_restore.py recovery_node.py ./
COPY site_path.py /probe.py
