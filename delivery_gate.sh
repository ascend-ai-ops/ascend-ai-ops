#!/usr/bin/env bash
set -euo pipefail
name="delivery-$$"
secret=$(openssl rand -hex 20)
trap 'docker rm -f "$name-grafana" "$name-prom" "$name" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$name" --network none --init --cpus=2 --memory=6g --shm-size=512m \
  -e SAMPLE=a -v "$PWD/slot-seal.json:/seal.json:ro" slot-lab sleep 540
docker run -d --name "$name-prom" --network "container:$name" \
  -v "$PWD/evening.yml:/etc/prom.yml:ro" prom/prometheus:v3.5.0 \
  --config.file=/etc/prom.yml --storage.tsdb.path=/prometheus
docker run -d --name "$name-grafana" --network "container:$name" \
  -e GF_SECURITY_ADMIN_PASSWORD="$secret" -e GF_ANALYTICS_REPORTING_ENABLED=false \
  -e GF_SECURITY_DISABLE_GRAVATAR=true -e GF_ANALYTICS_CHECK_FOR_UPDATES=false \
  -e GF_PLUGINS_PREINSTALL_DISABLED=true grafana/grafana:12.1.0
docker exec -e GF_SECURITY_ADMIN_PASSWORD="$secret" "$name" python -Bu handoff_live.py
docker cp "$name:/tmp/result.json" slot-a.json
