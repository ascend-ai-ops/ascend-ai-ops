#!/usr/bin/env bash
set -euo pipefail
secret=$(openssl rand -hex 20)
cleanup() {
  docker rm -f client copy-east copy-west site-grafana site-prom monitor >/dev/null 2>&1 || true
  docker network rm net-east net-west || true
  docker volume rm site-east site-west || true
}
trap cleanup EXIT
docker pull python:3.11-slim
docker run -d --name monitor --network none -v "$PWD/observability:/work/observability:ro" \
  -v "$PWD/examples/load-candidate.json:/work/examples/load-candidate.json:ro" \
  -e GF_SECURITY_ADMIN_PASSWORD="$secret" python:3.11-slim python -B /work/observability/site_monitor.py serve
docker run -d --name site-prom --network container:monitor -v "$PWD/observability:/etc/ops:ro" \
  prom/prometheus:v3.5.0 --config.file=/etc/ops/live.yml --storage.tsdb.path=/prometheus
docker run -d --name site-grafana --network container:monitor -e GF_SECURITY_ADMIN_PASSWORD="$secret" \
  -e GF_ANALYTICS_REPORTING_ENABLED=false -e GF_ANALYTICS_CHECK_FOR_UPDATES=false \
  -e GF_PLUGINS_PREINSTALL_DISABLED=true grafana/grafana:12.1.0
docker exec monitor python -B /work/observability/site_monitor.py setup
python3 -Bu site_live.py
