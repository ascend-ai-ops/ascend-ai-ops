#!/usr/bin/env bash
set -euo pipefail
runner="ops-delivery-$$"
secret=$(openssl rand -hex 20)
cleanup() {
  docker rm -f "$runner-grafana" "$runner-prom" "$runner" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker run -d --name "$runner" --network none -v "$PWD/observability:/work/observability:ro" -v "$PWD/examples/load-candidate.json:/work/examples/load-candidate.json:ro" \
  -v "$PWD/delivery-metrics.json:/work/delivery-metrics.json:ro" -e GF_SECURITY_ADMIN_PASSWORD="$secret" python:3.12-slim sleep 480
docker run -d --name "$runner-prom" --network "container:$runner" \
  -v "$PWD/observability:/etc/ops:ro" prom/prometheus:v3.5.0 \
  --config.file=/etc/ops/handoff.yml --storage.tsdb.path=/prometheus
docker run -d --name "$runner-grafana" --network "container:$runner" \
  -e GF_SECURITY_ADMIN_PASSWORD="$secret" -e GF_ANALYTICS_REPORTING_ENABLED=false \
  -e GF_ANALYTICS_CHECK_FOR_UPDATES=false -e GF_PLUGINS_PREINSTALL_DISABLED=true \
  grafana/grafana:12.1.0
docker exec "$runner" python -B /work/observability/handoff_live.py | tee -a "$GITHUB_STEP_SUMMARY"
docker cp "$runner:/tmp/handoff-trace.json" handoff-trace.json
if [[ "${1:-}" == "--confirmed" ]]; then
  docker cp "$runner:/tmp/delivery-proof.json" delivery-proof.json
fi
if [[ "${1:-}" == "--pipeline" ]]; then
  python3 -B proof_monitor.py verify | tee -a "$GITHUB_STEP_SUMMARY"
elif [[ "${1:-}" == "--recipient" ]]; then
  python3 -B recipient_watch.py verify | tee -a "$GITHUB_STEP_SUMMARY"
else
  python3 -B handoff_panel_review.py | tee -a "$GITHUB_STEP_SUMMARY"
fi
