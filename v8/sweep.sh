#!/usr/bin/env bash
set -eu
dir=$(dirname "$0")
python -m v8.sweep --config experiment.toml --root assets --model "$dir/policy.onnx" \
  --spec v7/conditions.toml --study "$dir/sweep.toml" --workers "${1:?workers}" --out "${2:?new CSV file}"
