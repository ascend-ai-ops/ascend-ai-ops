#!/usr/bin/env bash
set -euo pipefail
name=evening-$$
secret=$(openssl rand -hex 20)
signals=$(mktemp -d)
trap 'docker unpause "$name-grafana" >/dev/null 2>&1 || true; rm -rf "$signals"; docker rm -f "$name-grafana" "$name-prom" "$name" >/dev/null 2>&1 || true' EXIT
docker build -f order.Dockerfile -t "$name" .
docker run -d --name "$name" -v "$signals:/signals" -e STOP_PATH="${STOP_PATH:-}" -e INFLIGHT="${INFLIGHT:-0}" -e ORDER_OUTAGE="${ORDER_OUTAGE:-0}" --network none --init --cpus=2 --memory=6g --shm-size=512m \
  -e ORDER_RUN="$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" -e GITHUB_SHA="$GITHUB_SHA" -e GF_SECURITY_ADMIN_PASSWORD="$secret" "$name" sleep 540
docker run -d --name "$name-prom" --network "container:$name" \
  -v "$PWD/evening.yml:/etc/prom.yml:ro" prom/prometheus:v3.5.0 \
  --config.file=/etc/prom.yml --storage.tsdb.path=/prometheus
docker run -d --name "$name-grafana" --network "container:$name" \
  -e GF_SECURITY_ADMIN_PASSWORD="$secret" -e GF_ANALYTICS_REPORTING_ENABLED=false \
  -e GF_ANALYTICS_CHECK_FOR_UPDATES=false -e GF_PLUGINS_PREINSTALL_DISABLED=true grafana/grafana:12.1.0
flags=()
review=order_review.py
if [[ "${ORDER_OUTAGE:-0}" == 2 ]]; then flags+=(--stalled); fi
if [[ "${ORDER_OUTAGE:-0}" != 0 ]]; then
  review=outage_review.py
  docker exec "$name" python -B order_apply.py
  python3 -B outage_host.py "$name" "$signals" "$ORDER_OUTAGE"
else
  docker exec "$name" python -u order_live.py
fi
docker cp "$name:/tmp/order.json" order.json
if [[ "${INFLIGHT:-0}" == 1 && "${ORDER_OUTAGE:-0}" == 2 ]]; then
  review=inflight_review.py
  flags=("${STOP_PATH:-}")
fi
python3 -B "$review" order.json "$GITHUB_SHA" "$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" "${flags[@]}" | tee -a "$GITHUB_STEP_SUMMARY"
