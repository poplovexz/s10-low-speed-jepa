#!/usr/bin/env bash
set -euo pipefail
dir=$(dirname "$0")
python -m v8.check --model "$dir/policy.onnx" --folder "${1:?result folder}" \
  --config experiment.toml --schema v7/peer.toml --conditions v7/conditions.toml \
  --rules v7/compare.toml --sweep "$dir/sweep.toml" --modes short long load
