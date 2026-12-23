
# Append only in the cross-runner lab. Normal engine benchmarks retain native dispatch.
ENV OPS_REPLAY_PROFILE=portable-v1 ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE DNNL_MAX_CPU_ISA=SSE41 OPENBLAS_CORETYPE=NEHALEM
COPY recovery_profile.py ./
COPY screening_trial.py ./
