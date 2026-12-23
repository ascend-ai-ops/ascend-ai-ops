#!/usr/bin/env bash
set -euo pipefail
name=evening-$$
key="$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
if [[ -n "${METER_LAYOUT:-}" ]]; then
  [[ "$METER_LAYOUT" =~ ^(shared|separate|sliced)$ && "$METER_GROUP" =~ ^(A|B)$ ]]
  [[ "$STOP_PATH" == parallel && "$INFLIGHT" == 1 && "$ORDER_OUTAGE" == 2 ]]
  key="$key-$METER_GROUP"
  if [[ -n "${METER_RECOVERY:-}" ]]; then
    [[ "$METER_RECOVERY" =~ ^(cold|warm)$ && "$METER_PROTOCOL" == slices && "$METER_LAYOUT" == sliced ]]
    key="$key-$METER_RECOVERY"
  fi
  key="$key-$METER_LAYOUT"
fi
secret=$(openssl rand -hex 20)
signals=$(mktemp -d)
volume=""
cleanup() {
  docker unpause "$name-grafana" >/dev/null 2>&1 || true
  docker rm -f "$name-grafana" "$name-prom" "$name" >/dev/null 2>&1 || true
  if [[ -n "$volume" ]]; then docker volume rm "$volume" >/dev/null; fi
  rm -rf "$signals"
}
trap cleanup EXIT
mount=()
if [[ -n "${METER_RECOVERY:-}" ]]; then
  [[ "${METER_LAYOUT:-}" == sliced ]]
  volume=$(docker volume create)
  mount=(--mount "type=volume,src=$volume,dst=/meter" -e METER_RECOVERY="$METER_RECOVERY")
fi
docker build -f order.Dockerfile -t "$name" .
docker run -d --name "$name" "${mount[@]}" -v "$signals:/signals" -e METER_LAYOUT="${METER_LAYOUT:-}" -e STOP_PATH="${STOP_PATH:-}" -e INFLIGHT="${INFLIGHT:-0}" -e ORDER_OUTAGE="${ORDER_OUTAGE:-0}" --network none --init --cpus=2 --memory=6g --shm-size=512m \
  -e ORDER_RUN="$key" -e GITHUB_SHA="$GITHUB_SHA" -e GF_SECURITY_ADMIN_PASSWORD="$secret" "$name" sleep 540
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
  if ! python3 -B outage_host.py "$name" "$signals" "$ORDER_OUTAGE"; then
    if [[ "${METER_PROTOCOL:-}" == slices && -d results ]]; then
      docker cp "$name:/tmp/order.json" "results/rejected-$METER_LAYOUT.json" || true
    fi
    exit 1
  fi
else
  docker exec "$name" python -u order_live.py
fi
docker cp "$name:/tmp/order.json" order.json
if [[ "${INFLIGHT:-0}" == 1 && "${ORDER_OUTAGE:-0}" == 2 ]]; then
  review=inflight_review.py
  flags=("${STOP_PATH:-}")
  if [[ -n "${METER_LAYOUT:-}" ]]; then
    review=meter_review.py
    flags=("$METER_LAYOUT")
  fi
fi
if [[ -n "$volume" ]]; then
  docker rm -f "$name-grafana" "$name-prom" >/dev/null
  docker rm -f "$name" >/dev/null
  docker run --rm --network none --read-only --memory=256m --cpus=1 \
    --mount "type=volume,src=$volume,dst=/meter,readonly" "$name" \
    python -B meter_takeover.py verify > "$signals/volume.json"
  python3 -B takeover_review.py order.json "$GITHUB_SHA" "$key" "$METER_RECOVERY" "$signals/volume.json" | tee -a "$GITHUB_STEP_SUMMARY"
  exit 0
fi
python3 -B "$review" order.json "$GITHUB_SHA" "$key" "${flags[@]}" | tee -a "$GITHUB_STEP_SUMMARY"
