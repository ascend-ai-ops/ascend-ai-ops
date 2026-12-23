#!/usr/bin/env bash
set -euo pipefail
runner="ops-share-$$"
secret=$(openssl rand -hex 20)
cleanup() {
  docker rm -f "$runner-grafana" "$runner-prom" "$runner" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker run -d --name "$runner" --network none --memory=1g --cpus=1 \
  -v "$PWD:/work:ro" -w /work -e GF_SECURITY_ADMIN_PASSWORD="$secret" python:3.12-slim sleep 420
docker run -d --name "$runner-prom" --network "container:$runner" \
  -v "$PWD/observability:/etc/ops:ro" prom/prometheus:v3.5.0 \
  --config.file=/etc/ops/sharing.yml --storage.tsdb.path=/prometheus
docker run -d --name "$runner-grafana" --network "container:$runner" \
  -e GF_SECURITY_ADMIN_PASSWORD="$secret" -e GF_ANALYTICS_REPORTING_ENABLED=false \
  -e GF_ANALYTICS_CHECK_FOR_UPDATES=false -e GF_PLUGINS_PREINSTALL_DISABLED=true \
  grafana/grafana:12.1.0
docker exec -e GITHUB_SHA -e RUN_KEY="$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" "$runner" python -B "${WATCH_PROGRAM:-sharing_watch.py}"
docker cp "$runner:/tmp/watch.json" watch.json
