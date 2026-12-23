#!/usr/bin/env bash
set -euo pipefail
name="reserve-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
case $1 in
  start)
    mkdir -p transfer
    docker run -d --name "$name" --init --network none --cpus=2 --memory=6g --shm-size=512m \
      -e TRIAL -e GITHUB_SHA -v "$PWD/out:/out" -v "$PWD/transfer:/transfer:ro" relay-lab \
      python -u relay_actor.py standby
    for i in {1..200}; do
      if [[ -f out/ready ]]; then exit 0; fi
      if [[ $(docker inspect -f '{{.State.Running}}' "$name") != true ]]; then break; fi
      sleep 1
    done
    docker logs "$name"
    exit 1 ;;
  commit)
    touch out/transferred
    status=$(timeout 180 docker wait "$name")
    docker logs "$name"
    test "$status" = 0 ;;
  stop) docker rm -f "$name" >/dev/null 2>&1 || true ;;
  *) exit 1 ;;
esac
