#!/usr/bin/env bash
set -euo pipefail
export TRIAL="$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
mkdir -p results
measure() {
  local stage=$1 mode=$2
  local args=(--rm --network none --cpus=2 --memory=6g -e TRIAL -e SITE -e GITHUB_SHA -v "$PWD/results:/out")
  local cmd=()
  if [[ $mode != native ]]; then
    args+=(-e OPS_REPLAY_PROFILE=portable-v1 -e ATEN_CPU_CAPABILITY=default -e MKL_CBWR=COMPATIBLE -e DNNL_MAX_CPU_ISA=SSE41 -e OPENBLAS_CORETYPE=NEHALEM)
  fi
  if [[ $mode == fixed ]]; then cmd=(/usr/bin/qemu-x86_64 -cpu Nehalem); fi
  if [[ $stage == resume ]]; then args+=(-v "$PWD/transfer:/transfer:ro"); fi
  echo "$SITE $stage $mode"
  local start finish
  start=$(date +%s%N)
  timeout 150s docker run "${args[@]}" migrate-lab "${cmd[@]}" /usr/local/bin/python migration_lab.py "$stage" "$mode"
  finish=$(date +%s%N)
  echo "$((finish-start))" > "results/$mode-$stage.ns"
}
if [[ $1 == train ]]; then
  docker build -f migration.Dockerfile -t migrate-lab .
  docker run --rm --network none migrate-lab /usr/bin/qemu-x86_64 --version > results/emulator.txt
  for m in native portable fixed; do measure first "$m"; done
  for m in fixed portable native; do measure second "$m"; done
  python3 -B migration_review.py collect
elif [[ $1 == resume ]]; then
  for mode in native portable fixed; do
    if [[ -f "transfer/$mode.pt" ]]; then measure resume "$mode"; fi
  done
  python3 -B migration_review.py finish
else
  exit 1
fi
