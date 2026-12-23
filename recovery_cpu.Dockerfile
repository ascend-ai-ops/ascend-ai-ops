
# Append only in the cross-runner lab. Normal engine benchmarks retain native dispatch.
ENV OPS_REPLAY_PROFILE=portable-v1 ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE DNNL_MAX_CPU_ISA=SSE41 OPENBLAS_CORETYPE=NEHALEM
COPY recovery_profile.py ./
COPY screening_trial.py ./
COPY version_store.py version_reader.py recovery_fence.py durable_budget.py journey_budget.py journey_ledger.py site_window.py ./
