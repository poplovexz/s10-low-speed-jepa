#!/usr/bin/env bash
set -eu
folder=${1:?results folder}
output=${2:?new CSV for verification results}
python -m v7.review --config experiment.toml --rules v7/compare.toml --folder "$folder" \
  --model v7/policy.onnx --peer v7/peer.toml --sdk sdk.toml --out "$output"
