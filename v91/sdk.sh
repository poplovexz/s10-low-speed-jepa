#!/usr/bin/env bash
set -euo pipefail
out=${1:?results}
checkout=${2:?SDK checkout}
model=${MODEL:-v91/policy.onnx}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
opts=(--config experiment.toml --root assets)
python sim.py "${opts[@]}" --small --policy "$model" --out "$out/nominal"
python -m v7.checkpoint "${opts[@]}" --audit v7/audit.toml --gait v8/base.toml --data "$out/nominal" --policy "$model" --out "$out/parity.json"
python prepare_sdk.py --config experiment.toml --spec sdk.toml --checkout "$checkout" --policy "$model" --reference "$out/parity.json" --out "$work/ws"
sdk="$work/ws/src/S10_sdk_deploy"
bash build_runner.sh "$sdk" x86 "$work/runner"
compare=(--config experiment.toml --spec sdk.toml --runner "$work/runner" --sdk "$sdk")
python sdk_test.py "${compare[@]}" --reference "$out/nominal" --out "$out/sdk-nominal.csv"
python -m v7.precision "${compare[@]}" --out "$out/sdk-precision.csv"
