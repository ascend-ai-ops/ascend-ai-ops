#!/usr/bin/env bash
set -euo pipefail
runner="ops-watch-$$"
secret=$(openssl rand -hex 20)
cleanup() {
  docker rm -f "$runner-grafana" "$runner-prom" "$runner" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker run -d --name "$runner" --network none -v "$PWD/observability:/work/observability:ro" -v "$PWD/examples/load-candidate.json:/work/examples/load-candidate.json:ro" \
  -v "$PWD/domain_ops.py:/work/domain_ops.py:ro" -e GF_SECURITY_ADMIN_PASSWORD="$secret" python:3.12-slim sleep 480
docker run -d --name "$runner-prom" --network "container:$runner" \
  -v "$PWD/observability:/etc/ops:ro" prom/prometheus:v3.5.0 \
  --config.file=/etc/ops/live.yml --storage.tsdb.path=/prometheus
docker run -d --name "$runner-grafana" --network "container:$runner" \
  -e GF_SECURITY_ADMIN_PASSWORD="$secret" -e GF_ANALYTICS_REPORTING_ENABLED=false \
  -e GF_ANALYTICS_CHECK_FOR_UPDATES=false -e GF_PLUGINS_PREINSTALL_DISABLED=true \
  grafana/grafana:12.1.0
docker exec "$runner" python -B /work/observability/live.py | tee -a "$GITHUB_STEP_SUMMARY"
docker exec -e GITHUB_SHA -e PYTHONPATH=/work "$runner" python -B /work/observability/path_live.py | tee -a "$GITHUB_STEP_SUMMARY"
docker cp "$runner:/tmp/pathtrace.json" pathtrace.json
python3 -B path_review.py pathtrace.json "${GITHUB_SHA:-local}" | tee -a "$GITHUB_STEP_SUMMARY"
