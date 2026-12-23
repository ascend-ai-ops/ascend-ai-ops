#!/usr/bin/env bash
set -euo pipefail
mkdir -p out
case "$1" in
  build)
    docker build -f migration.Dockerfile -t relay-base .
    docker build -f relay.Dockerfile -t relay-lab .
    ;;
  source|target|screen|preflight)
    args=()
    if [[ "$1" == target ]]; then args+=(-v "$PWD/transfer:/transfer:ro"); fi
    docker run --rm --init --network none --cpus=2 --memory=6g --shm-size=512m \
      -e TRIAL -e GITHUB_SHA -v "$PWD/out:/out" "${args[@]}" relay-lab python -u relay_actor.py "$1"
    ;;
  *) exit 1 ;;
esac
