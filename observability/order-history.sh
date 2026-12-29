#!/usr/bin/env bash
# The only input on stdin is the pinned dashboard. Keep stdout for the checked API results.
set -euo pipefail
[[ $# == 1 && -r "$1/ascend_ops_order_history.prom" ]]
runner="ops-history-$$"
cleanup() {
  docker rm -fv "$runner-grafana" "$runner-prom" "$runner-node" "$runner" >/dev/null
}
trap cleanup EXIT
trap 'exit 1' INT TERM

GF_SECURITY_ADMIN_PASSWORD=$(openssl rand -hex 24)
export GF_SECURITY_ADMIN_PASSWORD
docker run -d --name "$runner" --network none -e GF_SECURITY_ADMIN_PASSWORD \
  -v "$PWD/observability/order_history_live.py:/query.py:ro" python:3.12-slim sleep 320 >/dev/null
shared=(--network "container:$runner")
# The private directory belongs to the runner. No host collectors or permission widening.
docker run -d --name "$runner-node" "${shared[@]}" --user "$(id -u):$(id -g)" \
  -v "$1:/textfile:ro" prom/node-exporter:v1.9.1 --web.listen-address=127.0.0.1:9100 \
  --collector.disable-defaults --collector.textfile --collector.textfile.directory=/textfile >/dev/null
docker run -d --name "$runner-prom" "${shared[@]}" \
  -v "$PWD/observability/order-history.yml:/etc/prometheus/history.yml:ro" prom/prometheus:v3.5.0 \
  --config.file=/etc/prometheus/history.yml --storage.tsdb.path=/prometheus \
  --web.listen-address=127.0.0.1:9090 >/dev/null
docker run -d --name "$runner-grafana" "${shared[@]}" -e GF_SERVER_HTTP_ADDR=127.0.0.1 \
  -e GF_SECURITY_ADMIN_PASSWORD -e GF_ANALYTICS_REPORTING_ENABLED=false \
  -e GF_ANALYTICS_CHECK_FOR_UPDATES=false -e GF_PLUGINS_PREINSTALL_DISABLED=true \
  grafana/grafana:12.1.0 >/dev/null
docker exec -i "$runner" python -B /query.py
