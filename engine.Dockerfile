RUN pip install --no-cache-dir onnx==1.18.0 onnxruntime==1.22.1
COPY clock_trial.py clock_review.py pressure.py optimize.py campaign.py matrix_trial.py matrix_review.py matrix_guard.py ./
COPY engine_path.py engine_live.py ./
COPY engine_restart.py engine_authority.py ./
COPY engine_idle.py ./
