#!/usr/bin/env bash
set -euo pipefail
name=evening-$$
key="$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
if [[ -n "${METER_LAYOUT:-}" ]]; then
  [[ "$METER_LAYOUT" =~ ^(shared|separate|sliced)$ && "$METER_GROUP" =~ ^(A|B)$ ]]
  [[ "$STOP_PATH" == parallel && "$INFLIGHT" == 1 && "$ORDER_OUTAGE" == 2 ]]
  if [[ -n "${METER_WAIT:-}" ]]; then
    [[ "$METER_WAIT" =~ ^(short|default)$ && "$METER_RECOVERY" == warm && "$METER_BOUNDED" == 1 ]]
    key="$key-$METER_WAIT"
  fi
  key="$key-$METER_GROUP"
  if [[ -n "${METER_RECOVERY:-}" ]]; then
    [[ "$METER_RECOVERY" =~ ^(cold|warm)$ && "$METER_PROTOCOL" == slices && "$METER_LAYOUT" == sliced ]]
    if [[ "${METER_BOUNDED:-}" == 1 ]]; then key="$key-bounded"; fi
    key="$key-$METER_RECOVERY"
  fi
  key="$key-$METER_LAYOUT"
fi
secret=$(openssl rand -hex 20)
signals=$(mktemp -d)
volume=""
removed=0
cleanup() {
  if [[ "$removed" == 0 ]]; then
    docker unpause "$name-grafana" >/dev/null 2>&1 || true
    docker rm -f "$name-grafana" "$name-prom" "$name" >/dev/null 2>&1 || true
  fi
  if [[ -n "${spare:-}" ]]; then docker rm -f "$spare" >/dev/null 2>&1 || true; fi
  if [[ -n "$volume" ]]; then docker volume rm "$volume" >/dev/null; fi
  rm -rf "$signals"
}
trap cleanup EXIT
mount=()
usage=""
order_file=order.json
if [[ -n "${METER_RECOVERY:-}" ]]; then
  [[ "${METER_LAYOUT:-}" == sliced ]]
  volume=$(docker volume create)
  mount=(--mount "type=volume,src=$volume,dst=/meter" -e METER_RECOVERY="$METER_RECOVERY")
fi
if [[ "${OPS_STREAM:-0}" == 1 && "${OPS_TOKEN_LANE:-serial}" == split ]]; then
  usage="${OPS_RECEIVE_DIR:?missing dedicated usage directory}/usage"
  order_file="$OPS_RECEIVE_DIR/writer.json"
  [[ "${OPS_ADMISSION_SHA256:-}" =~ ^[0-9a-f]{64}$ && -d "$usage" && -f "$usage/inference.db" ]]
  [[ -z "$volume" && -z "${METER_LAYOUT:-}" && "${METER_BOUNDED:-0}" != 1 ]]
  mount+=(--mount "type=bind,src=$PWD/admission.json,dst=/lab/admission.json,readonly" -e OPS_ADMISSION_SHA256)
  mount+=(--mount "type=bind,src=$usage,dst=/ordinary-usage")
  if [[ "${OPS_CHECKPOINT_EXPORT:-0}" == 1 ]]; then
    [[ -f "$OPS_RECEIVE_DIR/source/receipt" ]]
    mount+=(--mount "type=bind,src=$OPS_RECEIVE_DIR/source,dst=/copy" -e OPS_CHECKPOINT_EXPORT)
  fi
fi
build=()
if [[ -n "$usage" ]]; then
  [[ "${OPS_TRAJECTORY_GRANT:-}" == local-step4-once ]]
  build=(--target trajectory --build-arg ORDER_PYTHON=3.12)
fi
docker build "${build[@]}" -f order.Dockerfile -t "$name" .
cpus=2
memory=6144m
image="$name"
if [[ -n "$usage" ]]; then
  # Import in a disposable process before any training. No mounts, grants or worker receipts.
  image=$(docker image inspect --format '{{.Id}}' "$name")
  if ! docker run --rm --pull=never --network none --read-only --user 65534:65534 \
      --cap-drop=ALL --security-opt=no-new-privileges --cpus="$cpus" --memory="$memory" \
      "$image" python -B -c 'from order_trajectory import runtime; print("Trajectory import only", runtime()[-1])'; then
    reason="Agent Lightning 轨迹镜像导入预检失败，训练未启动。请查看上方 runtime() 日志。"
    echo "::error::$reason"
    echo "$reason" >> "$GITHUB_STEP_SUMMARY"
    exit 1
  fi
fi
spare=""
if [[ "${METER_BOUNDED:-}" == 1 && "$METER_RECOVERY" == warm ]]; then
  cpus=1.75
  memory=6112m
  spare=$(docker run -d --mount "type=volume,src=$volume,dst=/meter" --network none --read-only \
    --cpus=0.25 --memory=32m --memory-swap=32m "$name" python -B meter_takeover.py listen "$key")
  mount+=(-e METER_ISOLATED=1)
fi
docker run -d --name "$name" "${mount[@]}" -v "$signals:/signals" -e METER_LAYOUT="${METER_LAYOUT:-}" -e METER_WAIT="${METER_WAIT:-}" -e STOP_PATH="${STOP_PATH:-}" -e INFLIGHT="${INFLIGHT:-0}" -e ORDER_OUTAGE="${ORDER_OUTAGE:-0}" --network none --init --cpus="$cpus" --memory="$memory" --shm-size=512m \
  -e OPS_TOKEN_LANE="${OPS_TOKEN_LANE:-serial}" -e OPS_STREAM="${OPS_STREAM:-0}" -e SLOT_SITE="${SLOT_SITE:-}" -e SLOT_TRIAL="${SLOT_TRIAL:-0}" -e ORDER_RUN="$key" -e GITHUB_SHA="$GITHUB_SHA" -e GF_SECURITY_ADMIN_PASSWORD="$secret" "$image" sleep 540
if [[ -n "$usage" ]]; then
  binding='{{range .Mounts}}{{if eq .Destination "/ordinary-usage"}}{{.Type}}:{{.RW}}:{{.Source}}{{end}}{{end}}'
  [[ "$(docker inspect --format "$binding" "$name")" == "bind:true:$usage" ]]
  if [[ "${OPS_CHECKPOINT_EXPORT:-0}" == 1 ]]; then
    docker inspect --format '{{.Image}}' "$name" > "$OPS_RECEIVE_DIR/image"
  fi
fi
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
    if [[ -n "$usage" ]]; then
      docker cp "$name:/tmp/order.json" "$order_file" || true
    fi
    if [[ -n "${METER_WAIT:-}" ]]; then
      docker cp "$name:/tmp/refusal.json" "results/refusal-$METER_WAIT.json" || true
    elif [[ "${METER_PROTOCOL:-}" == slices && -d results ]]; then
      docker cp "$name:/tmp/order.json" "results/rejected-$METER_LAYOUT.json" || true
    fi
    exit 1
  fi
else
  docker exec "$name" python -u order_live.py
fi
if [[ -n "$usage" ]]; then
  # The runner may collect only after Docker has released the sole writable bind.
  python3 -B - "$name" "$signals" "$order_file" <<'PY'
import json, subprocess, sys
from pathlib import Path
from time import monotonic_ns
name, signals, output = sys.argv[1:]
clocks = dict(copy_start_ns=monotonic_ns())
subprocess.run(["docker", "cp", name+":/tmp/order.json", output+".pending"], check=True)
clocks["copied_ns"] = monotonic_ns()
subprocess.run(["docker", "rm", "-f", name+"-grafana", name+"-prom"], check=True, stdout=subprocess.DEVNULL)
clocks["sidecars_removed_ns"] = monotonic_ns()
subprocess.run(["docker", "rm", "-f", name], check=True, stdout=subprocess.DEVNULL)
clocks["removed_ns"] = monotonic_ns()
ready = Path(signals) / "order-ready"
if ready.is_file():
    row = json.loads(ready.read_bytes())
    clocks.update(ready_ns=row["ready_ns"], writer_sha256=row["writer_sha256"])
Path(output).with_name("clocks").write_text(json.dumps(clocks))
PY
  removed=1
  mv "$order_file.pending" "$order_file"
else
  docker cp "$name:/tmp/order.json" "$order_file"
fi
if [[ "${INFLIGHT:-0}" == 1 && "${ORDER_OUTAGE:-0}" == 2 ]]; then
  review=inflight_review.py
  flags=("${STOP_PATH:-}")
  if [[ -n "${METER_LAYOUT:-}" ]]; then
    review=meter_review.py
    flags=("$METER_LAYOUT")
  fi
fi
if [[ -n "$volume" ]]; then
  extra=()
  if [[ "${METER_BOUNDED:-}" == 1 ]]; then
    if [[ -n "$spare" ]]; then
      [[ "$(timeout 15 docker wait "$spare")" == 42 ]]
    fi
    docker inspect --format '{{.Id}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}} {{.HostConfig.MemorySwap}} {{.HostConfig.NetworkMode}} {{.State.OOMKilled}} {{.State.ExitCode}} {{.State.Status}}' "$name" ${spare:+"$spare"} >"$signals/containers"
    extra=("$signals/containers")
  fi
  docker rm -f "$name-grafana" "$name-prom" >/dev/null
  docker rm -f "$name" >/dev/null
  docker run --rm --network none --read-only --memory=256m --cpus=1 \
    --mount "type=volume,src=$volume,dst=/meter,readonly" "$name" \
    python -B meter_takeover.py verify > "$signals/volume.json"
  python3 -B takeover_review.py order.json "$GITHUB_SHA" "$key" "$METER_RECOVERY" "$signals/volume.json" "${extra[@]}" | tee -a "$GITHUB_STEP_SUMMARY"
  exit 0
fi
python3 -B "$review" "$order_file" "$GITHUB_SHA" "$key" "${flags[@]}" | tee -a "$GITHUB_STEP_SUMMARY"
