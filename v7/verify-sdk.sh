#!/usr/bin/env bash
set -euo pipefail
out=${1:?local results directory}
checkout=${2:?official sdk_deploy checkout}
python prepare_sdk.py --config experiment.toml --spec sdk.toml --checkout "$checkout" \
  --policy v7/policy.onnx --reference "$out/parity.json" --out "$out/ws"
sdk="$out/ws/src/S10_sdk_deploy"
bash build_runner.sh "$sdk" x86 "$out/runner"
python sdk_test.py --config experiment.toml --spec sdk.toml --runner "$out/runner" \
  --sdk "$sdk" --reference "$out/nominal" --out "$out/sdk-nominal.csv"
python -m v7.precision --config experiment.toml --spec sdk.toml --runner "$out/runner" \
  --sdk "$sdk" --out "$out/sdk-precision.csv"
