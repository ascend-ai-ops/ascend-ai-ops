FROM relay-base
RUN pip install --no-cache-dir ray==2.56.0
ENV RAY_USAGE_STATS_ENABLED=0 OPS_REPLAY_PROFILE=portable-v1 ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE DNNL_MAX_CPU_ISA=SSE41 OPENBLAS_CORETYPE=NEHALEM
COPY relay_contract.py relay_compute.py relay_actor.py lease_bill.py lease_review.py ./
