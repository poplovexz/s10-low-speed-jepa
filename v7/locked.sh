#!/usr/bin/env bash
set -euo pipefail
dest=${1:?output directory}
jobs=${2:?parallel workers}
peer=${3:?375 policy}
history=${4:?348 policy}
model=v7/policy.onnx
select=(python -m v7.locked --model "$model" --study v7/fresh.toml)
"${select[@]}" init --output "$dest/locked.toml"
bash v7/reference.sh --workers "$jobs" --policies "$model" "$peer" "$history" \
   --study "$dest/locked.toml" --sections holdout --out "$dest/locked-raw.csv"
"${select[@]}" review --spec v7/conditions.toml --rules v7/compare.toml \
   --raw "$dest/locked-raw.csv" --dest "$dest"
