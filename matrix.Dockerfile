FROM python:3.11-slim
RUN pip install --no-cache-dir numpy==2.2.6 onnx==1.18.0 onnxruntime==1.22.1 && pip install --no-cache-dir "torch==2.7.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
WORKDIR /lab
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY ray-source/ci/cpu_sequence.py ray-source/ci/cpu_harness.py clock_trial.py clock_review.py pressure.py optimize.py campaign.py matrix_trial.py matrix_review.py matrix_guard.py holdout_runner.py holdout.py ./
COPY command_reuse.py command_runner.py ./
COPY dispatch_policy.py dispatch_runner.py ./
COPY dispatch_restore.py restore_runner.py ./
COPY rollback_cross.py ./
