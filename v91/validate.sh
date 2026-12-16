#!/usr/bin/env bash
# Run from the project root. Use a new directory for each independent replay.
set -euo pipefail
out=${1:?results directory}
workers=${2:?concurrent simulations}
group=${3:?stage}
policy=${MODEL:-v91/policy.onnx}
parent=v9/policy.onnx
common=(--workers "$workers" --policies "$policy")
mkdir -p "$out"
case "$group" in
  paired)
    bash v91/stress.sh "$policy" "$workers" "$out/stress.csv" ;;
  old)
    bash v9/challenge.sh "${common[@]}" --frozen "$parent" --out "$out/old.csv" ;;
  fresh)
    bash v9/challenge.sh --policies "$policy" "$parent" --workers "$workers" --frozen "$policy" --out "$out/new.csv" ;;
  core)
    bash v9/pair.sh "$policy" "$workers" "$out/probes"
    bash v9/trace.sh "$out/probes/payload.csv" "$policy" "$workers" "$out/traces"
    bash v7/scenario.sh "${common[@]}" --out "$out/axes.csv" ;;
  bench)
    bash v6/bench.sh "${common[@]}" --sections flat transition payload near holdout brake_holdout --out "$out/bench.csv" ;;
  terrain)
    bash v6/terrain.sh "${common[@]}" --out "$out/terrain.csv" ;;
  lateral)
    mapfile -t ids < <(awk -F, '$6=="Y" {print $1}' v9/results/atlas.csv)
    bash v7/atlas.sh "${common[@]}" --data "${4:?terrain root}" --ids "${ids[@]}" --out "$out/lateral.csv" ;;
  *) echo "Unknown stage: $group" >&2; exit 1 ;;
esac
