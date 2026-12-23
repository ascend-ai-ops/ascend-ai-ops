FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends qemu-user && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.2.6 && pip install --no-cache-dir "torch==2.7.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /lab
COPY ray-source/ci/cpu_sequence.py ray-source/ci/cpu_harness.py assistant_drill.py tenant_drill.py lease_ledger.py lease_worker.py recovery_profile.py order_compat.py alarm_review.py alarm_reserve.py migration_lab.py ./
COPY checkpoint_start.py ./
