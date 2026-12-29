ARG ORDER_PYTHON=3.11
FROM python:${ORDER_PYTHON}-slim AS service
RUN pip install --no-cache-dir ray==2.56.0 numpy==2.2.6 && pip install --no-cache-dir "torch==2.7.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
WORKDIR /lab
ENV RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY ray-source/ci/cpu_sequence.py ray-source/ci/cpu_harness.py assistant_drill.py tenant_drill.py lease_ledger.py lease_worker.py reclaim_live.py reclaim_review.py pool_live.py pool_review.py inference_receipt.py blackout_live.py blackout_review.py alarm_reserve.py evening.py ./
COPY observability/live.py observability/
COPY examples/load-candidate.json examples/
COPY lease_bill.py lease_review.py order_flow.py order_review.py order_live.py ./
COPY alarm_journal.py alarm_review.py ./
COPY serving-source/serving.py order_planning.py planning_review.py site_probe.py ./
COPY serving-source/site.json serving-source/deploy.json serving-source/adopt.json placement/
COPY alarm_watch.py outage_live.py ./
COPY order_state.py recovery_profile.py order_compat.py outage_review.py ./
COPY checkpoint_start.py order_apply.py slot_gate.py returned_slot_live.py reentry_live.py ./

COPY meter_volume.py meter_takeover.py inference_store.py ./
COPY meter_batch.py meter_overlap.py meter_review.py ./
COPY handover_stop.py inflight_live.py inflight_review.py ./
COPY checkpoint_peer.py site_path.py ./

# Only operator_entry selects this stage. The default image keeps its original runtime.
FROM service AS trajectory
RUN pip install --only-binary=:all: --no-cache-dir fastapi==0.115.12 starlette==0.46.2 \
    pydantic==2.11.7 pydantic-core==2.33.2 annotated-types==0.7.0 typing-inspection==0.4.1 \
    typing-extensions==4.14.1 anyio==4.9.0 sniffio==1.3.1 idna==3.10 && pip check
COPY order_trajectory.py ./
COPY trajectory-source/LICENSE /lab/trajectory-source/LICENSE
COPY trajectory-source/agentlightning/ /lab/trajectory-source/agentlightning/

FROM service AS standard
