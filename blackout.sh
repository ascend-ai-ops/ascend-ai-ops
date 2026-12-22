#!/usr/bin/env bash
set -euo pipefail
name=evening-$$
secret=$(openssl rand -hex 20)
trap 'docker rm -f "$name-grafana" "$name-prom" "$name" >/dev/null 2>&1 || true' EXIT
docker build -f blackout.Dockerfile -t "$name" .
docker run -d --name "$name" --network none --init --cpus=2 --memory=6g --shm-size=512m \
  -e GITHUB_SHA="$GITHUB_SHA" -e GF_SECURITY_ADMIN_PASSWORD="$secret" "$name" sleep 540
docker run -d --name "$name-prom" --network "container:$name" \
  -v "$PWD/evening.yml:/etc/prom.yml:ro" prom/prometheus:v3.5.0 \
  --config.file=/etc/prom.yml --storage.tsdb.path=/prometheus
docker run -d --name "$name-grafana" --network "container:$name" \
  -e GF_SECURITY_ADMIN_PASSWORD="$secret" -e GF_ANALYTICS_REPORTING_ENABLED=false \
  -e GF_ANALYTICS_CHECK_FOR_UPDATES=false -e GF_PLUGINS_PREINSTALL_DISABLED=true grafana/grafana:12.1.0
docker exec "$name" python -u blackout_live.py
docker cp "$name:/tmp/blackout.json" blackout.json
python3 -B blackout_review.py blackout.json "$GITHUB_SHA" | tee -a "$GITHUB_STEP_SUMMARY"
