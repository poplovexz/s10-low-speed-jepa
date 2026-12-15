#!/usr/bin/env bash
set -euo pipefail
runner=${1:?native executable}
sdk=${2:?temporary local SDK test directory}
results=${3:?folder with nominal results}
mkdir -p "$sdk/policy"
ln -s "$PWD/assets/S10_description" "$sdk/S10_description"
cp v6/policy.onnx "$sdk/policy"
python sdk_test.py --config experiment.toml --spec sdk.toml --runner "$runner" --sdk "$sdk" \
  --reference "$results/nominal" --out "$results/sdk-nominal.csv"
